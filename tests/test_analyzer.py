import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from skin_analysis import analyze, compare  # noqa: E402

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")


def _load(name):
    img = cv2.imread(os.path.join(ASSETS, name))
    assert img is not None, name
    return img


def test_analyze_face1():
    r = analyze(_load("face1.jpg"))
    assert set(r["zones"]) == {"forehead", "t_zone", "cheek_left",
                               "cheek_right", "chin"}
    assert r["readings_count"] >= 31
    for z in r["zones"].values():
        assert 0 <= z["brightness_pct"] <= 100
        assert 0 <= z["shine_proxy_pct"] <= 100
    assert "medical" in r["disclaimer"]
    assert set(r["concerns"]) == {"wrinkles_lines", "dark_circles", "pores",
                                  "oiliness_shine", "pigmentation_spots",
                                  "skin_tone_evenness"}
    for name, c in r["concerns"].items():
        assert 0 <= c["score_0_100"] <= 100, name
        assert c["method"] and c["note"], name
        assert f"concerns.{name}.value" in r["readings"], name
    assert r["concerns"]["pigmentation_spots"]["value"] >= 0
    assert r["concerns"]["pores"]["value"] >= 0


def test_compare_same_photo_zero_delta():
    img = _load("face1.jpg")
    c = compare(img, img)
    assert all(v == 0 for v in c["deltas_after_minus_before"].values())
    # progress compare must carry the concern readings too
    assert any(k.startswith("concerns.wrinkles_lines")
               for k in c["deltas_after_minus_before"])
    assert set(c["before"]["concerns"]) == set(c["after"]["concerns"])


if __name__ == "__main__":
    test_analyze_face1()
    test_compare_same_photo_zero_delta()
    print("2/2 tests passed")
