from unittest import TestCase
import xml.etree.ElementTree as ET

from core.prosody import phrase, spoken_text
from core.voice_feedback import speech_cues


class LocalProsodyTests(TestCase):
    def test_only_local_prosody_can_reach_the_engine(self):
        speech = phrase('<audio src="remote">Go</audio> & <prosody rate="50">look</prosody> now?')
        self.assertEqual(speech.text, "Go and look now?")
        xml = ET.fromstring("<speech>" + speech.markup + "</speech>")
        self.assertEqual("".join(xml.itertext()), speech.text)
        self.assertTrue(list(xml))
        for child in xml:
            self.assertEqual(child.tag, "prosody")
            self.assertNotIn("volume", child.attrib)
            self.assertNotIn("50", child.attrib.values())

    def test_rendering_changes_only_presentation_of_measurements(self):
        self.assertEqual(spoken_text("1 m, 2.5m/s at -3 °C — 98%."),
                         "1 metre, 2.5 metres per second at minus 3 degrees Celsius, 98 percent.")
        self.assertEqual(spoken_text("1.0 ms < 3 ms"), "1.0 millisecond less than 3 milliseconds")
        self.assertEqual(spoken_text("Look at row 3 and chair 1L."), "Look at row 3 and chair 1L.")

    def test_articulation_slows_for_measurements_and_excludes_markup(self):
        speech = phrase("The desk is here, about 1.2 metres away.", "happy")
        self.assertEqual(len(speech.rates), len(speech.text.split()))
        self.assertEqual(speech.rates[0], 1.)
        self.assertLess(speech.rates[-1], 1.)
        result = speech_cues(speech.text, rates=speech.rates)
        self.assertGreater(result[-1][0], speech_cues(speech.text)[-1][0])
        self.assertIn('pitch="+', speech.markup)

    def test_plain_mode_and_short_acknowledgements_are_unmodified(self):
        self.assertEqual(phrase("Stop now!", "angry").markup, "Stop now!")
        message = "I have stopped the tracks."
        self.assertEqual(phrase(message, "happy", expressive=False).markup, message)
