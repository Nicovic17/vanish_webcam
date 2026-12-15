import cv2


def window_closed(title: str) -> bool:
    try:
        return cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error as error:
        # Qt deletes its GUI receiver when the last window closes.
        if error.code == cv2.Error.StsNullPtr:
            return True
        raise
