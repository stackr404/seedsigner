import logging
import re

from gettext import gettext as _
from seedsigner.helpers.l10n import mark_for_translation as _mft
from seedsigner.models.settings import SettingsConstants
from seedsigner.views.view import BackStackView, ErrorView, MainMenuView, NotYetImplementedView, View, Destination
from seedsigner.gui.components import FontAwesomeIconConstants, SeedSignerIconConstants
from seedsigner.gui.screens import RET_CODE__BACK_BUTTON, ButtonListScreen
from seedsigner.gui.screens.screen import ButtonOption

logger = logging.getLogger(__name__)



class ScanMenuView(View):
    """
    Home -> Scan: choose between the camera QR scanner and the Dot Map scanner.
    """
    SCAN_SEEDQR = ButtonOption("Scan SeedQR", SeedSignerIconConstants.QRCODE)
    SCAN_DOT_MAP = ButtonOption("Scan Dot Map", FontAwesomeIconConstants.BRAILLE)

    def run(self):
        button_data = [self.SCAN_SEEDQR, self.SCAN_DOT_MAP]
        selected_menu_num = self.run_screen(
            ButtonListScreen,
            title=_("Scan"),
            button_data=button_data,
            is_button_text_centered=False,
        )

        if selected_menu_num == RET_CODE__BACK_BUTTON:
            return Destination(BackStackView)

        if button_data[selected_menu_num] == self.SCAN_SEEDQR:
            # The general QR scanner: SeedQRs, but also PSBTs, descriptors, etc.
            return Destination(ScanView)

        elif button_data[selected_menu_num] == self.SCAN_DOT_MAP:
            return Destination(ScanDotMapView)



def load_scanned_seed(view: View, mnemonic: list, wordlist_language_code: str) -> Destination:
    """Make a scanned mnemonic the pending seed and continue as for a SeedQR."""
    from seedsigner.models.seed import Seed
    from .seed_views import SeedAddPassphraseView, SeedFinalizeView

    view.controller.storage.set_pending_seed(
        Seed(mnemonic=mnemonic, wordlist_language_code=wordlist_language_code)
    )
    if view.settings.get_value(SettingsConstants.SETTING__PASSPHRASE) == SettingsConstants.OPTION__REQUIRED:
        return Destination(SeedAddPassphraseView)
    return Destination(SeedFinalizeView)



class ScanView(View):
    """
        The catch-all generic scanning View that will accept any of our supported QR
        formats and will route to the most sensible next step.

        Can also be used as a base class for more specific scanning flows with
        dedicated errors when an unexpected QR type is scanned (e.g. Scan PSBT was
        selected but a SeedQR was scanned).
    """
    instructions_text = _mft("Scan a QR code")
    invalid_qr_type_message = _mft("QRCode not recognized or not yet supported.")


    def __init__(self):
        from seedsigner.models.decode_qr import DecodeQR

        super().__init__()
        # Define the decoder here to make it available to child classes' is_valid_qr_type
        # checks and so we can inject data into it in the test suite's `before_run()`.
        self.wordlist_language_code = self.settings.get_value(SettingsConstants.SETTING__WORDLIST_LANGUAGE)
        self.decoder: DecodeQR = DecodeQR(wordlist_language_code=self.wordlist_language_code)


    @property
    def is_valid_qr_type(self):
        return True


    def run(self):
        from seedsigner.gui.screens.scan_screens import ScanScreen

        # Start the live preview and background QR reading
        self.run_screen(
            ScanScreen,
            instructions_text=self.instructions_text,
            decoder=self.decoder
        )

        # A long scan might have exceeded the screensaver timeout; ensure screensaver
        # doesn't immediately engage when we leave here.
        self.controller.reset_screensaver_timeout()

        # Handle the results
        if self.decoder.is_complete:
            if not self.is_valid_qr_type:
                # We recognized the QR type but it was not the type expected for the
                # current flow.
                # Report QR types in more human-readable text (e.g. QRType
                # `seed__compactseedqr` as "seed: compactseedqr").
                # TODO: cleanup l10n presentation
                return Destination(ErrorView, view_args=dict(
                    title="Error",
                    status_headline=_("Wrong QR Type"),
                    text=_(self.invalid_qr_type_message) + f""", received "{self.decoder.qr_type.replace("__", ": ").replace("_", " ")}\" format""",
                    button_text="Back",
                    next_destination=Destination(BackStackView, skip_current_view=True),
                ))

            if self.decoder.is_seed:
                seed_mnemonic = self.decoder.get_seed_phrase()

                if not seed_mnemonic:
                    # seed is not valid, Exit if not valid with message
                    return Destination(NotYetImplementedView)
                else:
                    # Found a valid mnemonic seed! All new seeds should be considered
                    #   pending (might set a passphrase, SeedXOR, etc) until finalized.
                    return load_scanned_seed(self, seed_mnemonic, self.wordlist_language_code)
            
            elif self.decoder.is_psbt:
                from seedsigner.views.psbt_views import PSBTSelectSeedView
                psbt = self.decoder.get_psbt()
                self.controller.psbt = psbt
                self.controller.psbt_parser = None
                return Destination(PSBTSelectSeedView, skip_current_view=True)

            elif self.decoder.is_settings:
                from seedsigner.views.settings_views import SettingsIngestSettingsQRView
                data = self.decoder.get_settings_data()
                return Destination(SettingsIngestSettingsQRView, view_args=dict(data=data))
            
            elif self.decoder.is_wallet_descriptor:
                from embit.descriptor import Descriptor
                from seedsigner.views.seed_views import MultisigWalletDescriptorView
                descriptor_str = self.decoder.get_wallet_descriptor()

                try:
                    # We need to replace `/0/*` wildcards with `/{0,1}/*` in order to use
                    # the Descriptor to verify change, too.
                    orig_descriptor_str = descriptor_str
                    if len(re.findall (r'\[([0-9,a-f,A-F]+?)(\/[0-9,\/,h\']+?)\].*?(\/0\/\*)', descriptor_str)) > 0:
                        p = re.compile(r'(\[[0-9,a-f,A-F]+?\/[0-9,\/,h\']+?\].*?)(\/0\/\*)')
                        descriptor_str = p.sub(r'\1/{0,1}/*', descriptor_str)
                    elif len(re.findall (r'(\[[0-9,a-f,A-F]+?\/[0-9,\/,h,\']+?\][a-z,A-Z,0-9]*?)([\,,\)])', descriptor_str)) > 0:
                        p = re.compile(r'(\[[0-9,a-f,A-F]+?\/[0-9,\/,h,\']+?\][a-z,A-Z,0-9]*?)([\,,\)])')
                        descriptor_str = p.sub(r'\1/{0,1}/*\2', descriptor_str)
                except Exception as e:
                    logger.info(repr(e), exc_info=True)
                    descriptor_str = orig_descriptor_str

                descriptor = Descriptor.from_string(descriptor_str)

                if not descriptor.is_basic_multisig:
                    # TODO: Handle single-sig descriptors?
                    logger.info(f"Received single sig descriptor: {descriptor}")
                    return Destination(NotYetImplementedView)

                self.controller.multisig_wallet_descriptor = descriptor
                return Destination(MultisigWalletDescriptorView, skip_current_view=True)
            
            elif self.decoder.is_address:
                from seedsigner.views.seed_views import AddressVerificationStartView
                address = self.decoder.get_address()
                (script_type, network) = self.decoder.get_address_type()

                return Destination(
                    AddressVerificationStartView,
                    skip_current_view=True,
                    view_args={
                        "address": address,
                        "script_type": script_type,
                        "network": network,
                    }
                )
            
            elif self.decoder.is_sign_message:
                from seedsigner.views.seed_views import SeedSignMessageStartView
                qr_data = self.decoder.get_qr_data()

                return Destination(
                    SeedSignMessageStartView,
                    view_args=dict(
                        derivation_path=qr_data["derivation_path"],
                        message=qr_data["message"],
                    )
                )
            
            else:
                return Destination(NotYetImplementedView)

        elif self.decoder.is_invalid:
            # For now, don't even try to re-do the attempted operation, just reset and
            # start everything over.
            self.controller.resume_main_flow = None
            return Destination(ScanInvalidQRTypeView)

        return Destination(MainMenuView)



class ScanPSBTView(ScanView):
    instructions_text = _mft("Scan Transaction")
    invalid_qr_type_message = _mft("Expected a transaction")

    @property
    def is_valid_qr_type(self):
        return self.decoder.is_psbt



class ScanSeedQRView(ScanView):
    instructions_text = _mft("Scan SeedQR")
    invalid_qr_type_message = _mft("Expected a SeedQR")

    @property
    def is_valid_qr_type(self):
        return self.decoder.is_seed



class ScanWalletDescriptorView(ScanView):
    instructions_text = _mft("Scan descriptor")
    invalid_qr_type_message = _mft("Expected a wallet descriptor QR")

    @property
    def is_valid_qr_type(self):
        return self.decoder.is_wallet_descriptor



class ScanAddressView(ScanView):
    instructions_text = _mft("Scan address QR")
    invalid_qr_type_message = _mft("Expected an address QR")

    @property
    def is_valid_qr_type(self):
        return self.decoder.is_address



class ScanInvalidQRTypeView(View):
    def run(self):
        from seedsigner.gui.screens import WarningScreen

        # TODO: This screen says "Error" but is intentionally using the WarningScreen in
        # order to avoid the perception that something is broken on our end. This should
        # either change to use the red ErrorScreen or the "Error" title should be
        # changed to something softer.
        self.run_screen(
            WarningScreen,
            title=_("Error"),
            status_headline=_("Unknown QR Type"),
            text=_("QRCode is invalid or is a data format not yet supported."),
            button_data=[ButtonOption("Back to Main Menu")],
        )

        return Destination(MainMenuView, clear_history=True)



class ScanDotMapView(View):
    """
    Scan a Dot Map: 24 (or 12) rows of 11 dots, one row per BIP-39 word.

    The checksum in the last row is checked as read; if it fails, the grid is
    turned upside down and checked again, in case the card is held the wrong
    way around.
    """
    instructions_text = _mft("Scan Dot Map")

    def __init__(self):
        super().__init__()
        from seedsigner.models.seed import Seed
        self.wordlist_language_code = self.settings.get_value(SettingsConstants.SETTING__WORDLIST_LANGUAGE)
        self.wordlist = Seed.get_wordlist(self.wordlist_language_code)


    def run(self):
        from seedsigner.gui.screens.scan_screens import DotMapScanScreen

        result = self.run_screen(
            DotMapScanScreen,
            instructions_text=self.instructions_text,
            wordlist=self.wordlist,
        )
        self.controller.reset_screensaver_timeout()

        if not result:
            # Back button
            return Destination(BackStackView)

        if not result.is_valid:
            return Destination(ScanDotMapInvalidView, view_args=dict(num_rows=result.num_words),
                               skip_current_view=True)

        if result.is_ambiguous:
            # Valid both ways up: don't guess, ask how the card was held.
            return Destination(ScanDotMapOrientationView, view_args=dict(
                mnemonic=result.mnemonic,
                upside_down_mnemonic=result.upside_down_mnemonic,
            ), skip_current_view=True)

        if result.was_upside_down:
            logger.info("Dot Map was read upside down; using the rotated reading")
        return load_scanned_seed(self, result.mnemonic, self.wordlist_language_code)



class ScanDotMapOrientationView(View):
    """
    The scanned Dot Map is a valid seed both ways up (a different seed each
    way), so the camera alone can't tell which is right.
    """
    def __init__(self, mnemonic: list, upside_down_mnemonic: list):
        super().__init__()
        self.mnemonic = mnemonic
        self.upside_down_mnemonic = upside_down_mnemonic
        # TRANSLATOR_NOTE: Dot Map scanned with the card held upright; {} is the first seed word, e.g. Upright: "ozone"...
        self.UPRIGHT = ButtonOption(_("Upright: \"{}\"...").format(mnemonic[0]))
        # TRANSLATOR_NOTE: Dot Map scanned with the card upside down; {} is the first seed word
        self.UPSIDE_DOWN = ButtonOption(_("Upside down: \"{}\"...").format(upside_down_mnemonic[0]))


    def run(self):
        from seedsigner.gui.screens import WarningScreen

        button_data = [self.UPRIGHT, self.UPSIDE_DOWN]
        selected = self.run_screen(
            WarningScreen,
            title=_("Dot Map"),
            status_headline=_("Which way up?"),
            text=_("This Dot Map is a valid seed both ways up. How was the card held?"),
            button_data=button_data,
        )
        if selected == RET_CODE__BACK_BUTTON:
            return Destination(BackStackView)

        wordlist_language_code = self.settings.get_value(SettingsConstants.SETTING__WORDLIST_LANGUAGE)
        mnemonic = self.mnemonic if button_data[selected] == self.UPRIGHT else self.upside_down_mnemonic
        return load_scanned_seed(self, mnemonic, wordlist_language_code)



class ScanDotMapInvalidView(View):
    """
    A grid was read consistently but is not a seed: it fails the BIP-39
    checksum either way up, or it doesn't have 12 or 24 rows.
    """
    SCAN_AGAIN = ButtonOption("Scan again")

    def __init__(self, num_rows: int = 24):
        super().__init__()
        self.num_rows = num_rows


    def run(self):
        from seedsigner.gui.screens import WarningScreen
        from seedsigner.models.dot_map import SUPPORTED_ROW_COUNTS

        if self.num_rows in SUPPORTED_ROW_COUNTS:
            headline = _("Invalid checksum")
            text = _("These dots are not a valid seed, either way up. Check them and scan again.")
        else:
            headline = _("Not a seed")
            # TRANSLATOR_NOTE: A Dot Map with the wrong number of rows was scanned, e.g. "Found 23 rows. ..."
            text = _("Found {} rows. A seed's Dot Map has 12 or 24 rows.").format(self.num_rows)

        selected = self.run_screen(
            WarningScreen,
            title=_("Dot Map"),
            status_headline=headline,
            text=text,
            button_data=[self.SCAN_AGAIN],
        )
        if selected == RET_CODE__BACK_BUTTON:
            return Destination(BackStackView)
        return Destination(ScanDotMapView, skip_current_view=True)
