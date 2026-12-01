"""The raw preview's pure parts: the embedded JPEG and the TIFF orientation, on invented bytes."""
import struct, unittest
from classifier import preview


def jpeg(w, h, sof=0xC0, exif_thumb=b""):
    """A JPEG's segments up to its scan, a scan and an EOI; exif_thumb goes inside an APP1 before the frame."""
    app1 = b"\xff\xe1" + struct.pack(">H", 2 + len(exif_thumb)) + exif_thumb
    frame = bytes([0xFF, sof]) + struct.pack(">HBHHB", 8, 8, h, w, 0)   # length, precision, size, no components
    scan = b"\xff\xda" + struct.pack(">H", 2) + b"\x12\xff\x00\x34"   # a stuffed FF in the data
    return b"\xff\xd8" + app1 + frame + scan + b"\xff\xd9"


def tiff(orientation, order=">"):
    """A TIFF header and a first IFD with one entry, Orientation."""
    mark = b"MM" if order == ">" else b"II"
    entry = struct.pack(order + "HHIHH", 0x0112, 3, 1, orientation, 0)
    return mark + struct.pack(order + "HI", 42, 8) + struct.pack(order + "H", 1) + entry + struct.pack(order + "I", 0)


class PreviewTest(unittest.TestCase):
    def test_the_largest_jpeg_is_taken_whole(self):
        small, big = jpeg(160, 120), jpeg(3008, 2000, exif_thumb=jpeg(80, 60))
        data = tiff(1) + b"\x00" * 7 + small + b"raw" * 5 + big + b"tail"
        self.assertEqual(preview.largest_jpeg(data), big)   # its EXIF thumbnail's EOI doesn't end it

    def test_lossless_raw_data_and_files_without_a_jpeg_give_none(self):
        self.assertIsNone(preview.largest_jpeg(tiff(1) + jpeg(6000, 4000, sof=0xC3)))
        self.assertIsNone(preview.largest_jpeg(b"\xff\xd8\xff garbage"))

    def test_orientation_from_either_byte_order(self):
        self.assertEqual([preview.orientation(tiff(6)), preview.orientation(tiff(8, "<"))], [6, 8])
        self.assertEqual([preview.orientation(b"\xff\xd8"), preview.orientation(tiff(0))], [1, 1])

    def test_the_raw_file_of_a_photo(self):
        rec = {"files": [{"hash": "j", "type": "jpg"}, {"hash": "r", "type": "raw"}]}
        self.assertEqual([preview.raw_file(rec), preview.raw_file({"files": []})], ["r", None])
