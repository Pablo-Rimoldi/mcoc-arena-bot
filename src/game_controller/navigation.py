"""Menu navigation (work in progress): click on-screen buttons by template."""
import random
import time

from config.settings import config
import os


class Navigator:
    def __init__(self) -> None:
        self.assets = config.CONFIG_ASSETS_DIR

    def move_to_arena(self) -> None:
        self._click_template(os.path.join(self.assets, "fight_menu.png"))

    def _click_template(self, image_path: str, jitter: int = 5) -> None:
        import pyautogui  # imported lazily: not needed for training/inference
        pos = pyautogui.locateCenterOnScreen(image_path, confidence=.8)
        if pos is None:
            raise RuntimeError(f"Template not found on screen: {image_path}")
        pyautogui.moveTo(pos[0] + random.randint(-jitter, jitter),
                         pos[1] + random.randint(-jitter, jitter))
        pyautogui.click()
        time.sleep(1)


if __name__ == "__main__":
    time.sleep(5)
    Navigator().move_to_arena()
