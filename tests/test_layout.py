import json
import unittest

from src.layout import (
    build_layout,
    layout_to_json,
    layout_to_markdown,
    layout_to_plain_text,
)


def box(x1, y1, x2, y2, text, confidence=0.9):
    return [[x1, y1, x2, y2], text, confidence]


class LayoutTests(unittest.TestCase):
    def test_empty_and_whitespace_only_input_has_empty_outputs(self):
        for items in ([], [box(0, 0, 10, 10, " \t\n")]):
            with self.subTest(items=items):
                layout = build_layout(items)
                self.assertEqual(layout, {"blocks": []})
                self.assertEqual(layout_to_plain_text(layout), "")
                self.assertEqual(layout_to_markdown(layout), "")
                self.assertEqual(json.loads(layout_to_json(layout)), {"blocks": []})

    def test_shuffled_boxes_are_read_top_to_bottom_then_left_to_right(self):
        items = [
            box(50, 30, 80, 40, "world"),
            box(10, 10, 35, 20, "First"),
            box(10, 30, 40, 40, "Hello"),
            box(45, 10, 75, 20, "line"),
        ]
        layout = build_layout(items)
        self.assertEqual(
            [line["text"] for line in layout["blocks"][0]["lines"]],
            ["First line", "Hello world"],
        )
        self.assertEqual(layout_to_plain_text(layout), "First line Hello world")

    def test_large_vertical_gap_splits_paragraphs(self):
        layout = build_layout(
            [
                box(10, 10, 60, 20, "First"),
                box(10, 23, 80, 33, "continued"),
                box(10, 80, 60, 90, "Second"),
            ]
        )
        self.assertEqual(
            [block["text"] for block in layout["blocks"]],
            ["First continued", "Second"],
        )

    def test_taller_concise_line_is_heading_but_sentences_are_not(self):
        layout = build_layout(
            [
                box(10, 10, 90, 30, "Course title"),
                box(10, 38, 90, 48, "A normal sentence."),
                box(10, 55, 90, 65, "Amharic sentence።"),
            ]
        )
        self.assertEqual(
            [block["type"] for block in layout["blocks"]],
            ["heading", "paragraph"],
        )
        self.assertEqual(
            [line["text"] for line in layout["blocks"][1]["lines"]],
            ["A normal sentence.", "Amharic sentence።"],
        )

    def test_bullets_and_numbered_items_render_as_markdown(self):
        layout = build_layout(
            [
                box(10, 10, 75, 20, "- First item"),
                box(10, 25, 80, 35, "2) Second item"),
                box(10, 40, 75, 50, "• Third item"),
            ]
        )
        self.assertEqual(
            [block["type"] for block in layout["blocks"]],
            ["bullet", "numbered_item", "bullet"],
        )
        self.assertEqual(
            layout_to_markdown(layout),
            "- First item\n\n2. Second item\n\n- Third item",
        )
        self.assertEqual(
            layout_to_plain_text(layout),
            "- First item\n\n2) Second item\n\n• Third item",
        )

    def test_ethiopic_punctuation_spacing_and_turkish_nfc(self):
        layout = build_layout(
            [
                box(10, 10, 40, 20, "Merhaba"),
                box(42, 10, 45, 20, "፣"),
                box(48, 10, 75, 20, "dünya"),
                box(77, 10, 80, 20, "።"),
                box(10, 30, 40, 40, "አማርኛ፡ቋንቋ፤"),
                box(42, 30, 45, 40, "ጥሩ"),
            ]
        )
        self.assertEqual(
            layout_to_plain_text(layout),
            "Merhaba፣ dünya። አማርኛ ቋንቋ፤ ጥሩ",
        )
        self.assertEqual(layout["blocks"][0]["lines"][0]["text"], "Merhaba፣ dünya።")

        normalized = build_layout(
            [box(0, 0, 20, 10, "Turkc\u0327e ı ve ğ")]
        )
        self.assertEqual(layout_to_plain_text(normalized), "Turkçe ı ve ğ")

    def test_json_is_serializable_and_contains_block_summary(self):
        layout = build_layout([box(5, 8, 30, 18, "Hello", 0.75)])
        serialized = layout_to_json(layout)
        restored = json.loads(serialized)
        self.assertEqual(restored["blocks"][0]["type"], "paragraph")
        self.assertEqual(restored["blocks"][0]["bbox"], [5, 8, 30, 18])
        self.assertEqual(restored["blocks"][0]["confidence"], 0.75)
        self.assertEqual(restored["blocks"][0]["lines"][0]["text"], "Hello")


if __name__ == "__main__":
    unittest.main()
