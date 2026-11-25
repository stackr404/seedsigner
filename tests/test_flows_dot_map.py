"""Menu flows for scanning and exporting Dot Maps."""
from base import FlowTest, FlowStep

from embit import bip39

from seedsigner.gui.screens.screen import RET_CODE__BACK_BUTTON
from seedsigner.models.dot_map import decode_rows, mnemonic_to_rows, rotate_180
from seedsigner.models.seed import Seed
from seedsigner.models.settings import SettingsConstants
from seedsigner.views import scan_views, seed_views
from seedsigner.views.view import MainMenuView

WORDLIST = Seed.get_wordlist()
WORDS_24 = bip39.mnemonic_from_bytes(bytes(range(32))).split()
WORDS_12 = ("abandon " * 11 + "about").split()
# Valid seeds both ways up (a different seed upside down)
AMBIGUOUS_12 = bip39.mnemonic_from_bytes(bytes.fromhex("a4b1becbd8e5f2ff0c192633404d5a67")).split()


def _scan(words, upside_down=False, corrupt=False):
    rows = mnemonic_to_rows(words, WORDLIST)
    if corrupt:
        rows[3][4] ^= 1
    if upside_down:
        rows = rotate_180(rows)
    return decode_rows(rows, WORDLIST)


class TestScanMenuFlows(FlowTest):
    def test_scan_menu_offers_seedqr_and_dot_map(self):
        def check_buttons(view):
            assert view.SCAN_SEEDQR.button_label == "Scan SeedQR"
            assert view.SCAN_DOT_MAP.button_label == "Scan Dot Map"

        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, before_run=check_buttons,
                     button_data_selection=scan_views.ScanMenuView.SCAN_SEEDQR),
            FlowStep(scan_views.ScanView),
        ])


    def test_scan_dot_map_loads_seed(self):
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, button_data_selection=scan_views.ScanMenuView.SCAN_DOT_MAP),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_24)),
            FlowStep(seed_views.SeedFinalizeView),
        ])
        assert self.controller.storage.pending_seed.mnemonic_list == WORDS_24


    def test_scan_upside_down_dot_map_loads_seed(self):
        self.run_sequence([
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_12, upside_down=True)),
            FlowStep(seed_views.SeedFinalizeView),
        ])
        assert self.controller.storage.pending_seed.mnemonic_list == WORDS_12


    def test_scan_dot_map_with_bad_checksum(self):
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, button_data_selection=scan_views.ScanMenuView.SCAN_DOT_MAP),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_24, corrupt=True)),
            FlowStep(scan_views.ScanDotMapInvalidView, button_data_selection=scan_views.ScanDotMapInvalidView.SCAN_AGAIN),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_24)),
            FlowStep(seed_views.SeedFinalizeView),
        ])
        assert self.controller.storage.pending_seed.mnemonic_list == WORDS_24


    def test_scan_23_row_grid_is_not_a_seed(self):
        rows = mnemonic_to_rows(WORDS_24, WORDLIST)[:23]
        seen = []
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, button_data_selection=scan_views.ScanMenuView.SCAN_DOT_MAP),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=decode_rows(rows, WORDLIST)),
            FlowStep(scan_views.ScanDotMapInvalidView, before_run=lambda view: seen.append(view.num_rows),
                     button_data_selection=scan_views.ScanDotMapInvalidView.SCAN_AGAIN),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_24)),
            FlowStep(seed_views.SeedFinalizeView),
        ])
        assert seen == [23]


    def test_scan_dot_map_valid_both_ways_up_asks_orientation(self):
        result = _scan(AMBIGUOUS_12)
        assert result.is_ambiguous
        upside_down_words = result.upside_down_mnemonic

        def check_labels(view):
            assert AMBIGUOUS_12[0] in view.UPRIGHT.button_label
            assert upside_down_words[0] in view.UPSIDE_DOWN.button_label

        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, button_data_selection=scan_views.ScanMenuView.SCAN_DOT_MAP),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=result),
            FlowStep(scan_views.ScanDotMapOrientationView, before_run=check_labels, screen_return_value=1),
            FlowStep(seed_views.SeedFinalizeView),
        ])
        assert self.controller.storage.pending_seed.mnemonic_list == upside_down_words


    def test_scan_dot_map_back_button(self):
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SCAN),
            FlowStep(scan_views.ScanMenuView, button_data_selection=scan_views.ScanMenuView.SCAN_DOT_MAP),
            FlowStep(scan_views.ScanDotMapView, screen_return_value=None),
            FlowStep(scan_views.ScanMenuView),
        ])


    def test_scan_dot_map_passphrase_required(self):
        self.settings.set_value(SettingsConstants.SETTING__PASSPHRASE, SettingsConstants.OPTION__REQUIRED)
        self.run_sequence([
            FlowStep(scan_views.ScanDotMapView, screen_return_value=_scan(WORDS_24)),
            FlowStep(seed_views.SeedAddPassphraseView),
        ])



class TestExportDotMapFlows(FlowTest):
    def _load(self, words):
        self.controller.storage.set_pending_seed(Seed(mnemonic=words))
        self.controller.storage.finalize_pending_seed()


    def test_backup_menu_has_export_dot_map(self):
        self._load(WORDS_24)
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SEEDS),
            FlowStep(seed_views.SeedsMenuView, screen_return_value=0),
            FlowStep(seed_views.SeedOptionsView, button_data_selection=seed_views.SeedOptionsView.BACKUP),
            FlowStep(seed_views.SeedBackupView, button_data_selection=seed_views.SeedBackupView.EXPORT_DOT_MAP),
            FlowStep(seed_views.SeedTranscribeDotMapWholeView),
        ])


    def test_whole_view_back_button(self):
        self._load(WORDS_24)
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SEEDS),
            FlowStep(seed_views.SeedsMenuView, screen_return_value=0),
            FlowStep(seed_views.SeedOptionsView, button_data_selection=seed_views.SeedOptionsView.BACKUP),
            FlowStep(seed_views.SeedBackupView, button_data_selection=seed_views.SeedBackupView.EXPORT_DOT_MAP),
            FlowStep(seed_views.SeedTranscribeDotMapWholeView, screen_return_value=RET_CODE__BACK_BUTTON),
            FlowStep(seed_views.SeedBackupView),
        ])


    def test_transcribe_and_confirm(self):
        self._load(WORDS_12)
        seed = self.controller.storage.seeds[0]
        prompt = seed_views.SeedTranscribeDotMapConfirmPromptView
        self.run_sequence([
            FlowStep(seed_views.SeedTranscribeDotMapWholeView, screen_return_value=0),   # "Begin Dot Map"
            FlowStep(seed_views.SeedTranscribeDotMapZoomedInView),
            FlowStep(prompt, button_data_selection=prompt.SCAN),

            # a different (valid) seed
            FlowStep(seed_views.SeedTranscribeDotMapConfirmScanView, screen_return_value=_scan(WORDS_24)),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmWrongSeedView),
            FlowStep(seed_views.SeedTranscribeDotMapZoomedInView),

            # a transcription mistake: checksum fails
            FlowStep(prompt, button_data_selection=prompt.SCAN),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmScanView, screen_return_value=_scan(WORDS_12, corrupt=True)),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmInvalidView),
            FlowStep(seed_views.SeedTranscribeDotMapZoomedInView),

            # correct, even though the card was scanned upside down
            FlowStep(prompt, button_data_selection=prompt.SCAN),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmScanView, screen_return_value=_scan(WORDS_12, upside_down=True)),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmSuccessView),
            FlowStep(seed_views.SeedOptionsView),
        ], initial_destination_view_args=dict(seed=seed))


    def test_export_seed_valid_both_ways_up_warns_first(self):
        self._load(AMBIGUOUS_12)
        self.run_sequence([
            FlowStep(MainMenuView, button_data_selection=MainMenuView.SEEDS),
            FlowStep(seed_views.SeedsMenuView, screen_return_value=0),
            FlowStep(seed_views.SeedOptionsView, button_data_selection=seed_views.SeedOptionsView.BACKUP),
            FlowStep(seed_views.SeedBackupView, button_data_selection=seed_views.SeedBackupView.EXPORT_DOT_MAP),
            FlowStep(seed_views.SeedTranscribeDotMapOrientationWarningView, screen_return_value=0),
            FlowStep(seed_views.SeedTranscribeDotMapWholeView),
        ])


    def test_confirm_seed_valid_both_ways_up(self):
        """Scanning the card of such a seed either way up confirms it."""
        self._load(AMBIGUOUS_12)
        seed = self.controller.storage.seeds[0]
        prompt = seed_views.SeedTranscribeDotMapConfirmPromptView
        upside_down = decode_rows(rotate_180(mnemonic_to_rows(AMBIGUOUS_12, WORDLIST)), WORDLIST)
        assert upside_down.mnemonic != AMBIGUOUS_12    # read as the other seed...
        self.run_sequence([
            FlowStep(prompt, button_data_selection=prompt.SCAN),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmScanView, screen_return_value=upside_down),
            FlowStep(seed_views.SeedTranscribeDotMapConfirmSuccessView),   # ...but still matches
            FlowStep(seed_views.SeedOptionsView),
        ], initial_destination_view_args=dict(seed=seed))


    def test_done_without_confirming(self):
        self._load(WORDS_24)
        prompt = seed_views.SeedTranscribeDotMapConfirmPromptView
        self.run_sequence([
            FlowStep(prompt, button_data_selection=prompt.DONE),
            FlowStep(seed_views.SeedOptionsView),
        ], initial_destination_view_args=dict(seed=self.controller.storage.seeds[0]))


    def test_zoomed_in_view_blocks_screensaver(self):
        self._load(WORDS_24)
        self.run_sequence(
            initial_destination_view_args=dict(seed=self.controller.storage.seeds[0]),
            sequence=[
                FlowStep(seed_views.SeedTranscribeDotMapWholeView, screen_return_value=0),
                FlowStep(seed_views.SeedTranscribeDotMapZoomedInView, is_redirect=True),
            ])
        assert self.controller.is_screensaver_start_allowed == False
