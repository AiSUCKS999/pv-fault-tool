"""Browser channel shared by the foreground Playwright tests."""

import os


def browser_channel():
    return os.environ.get("PV_TEST_BROWSER_CHANNEL", "msedge" if os.name == "nt" else "chromium")


def launch_browser(playwright):
    return playwright.chromium.launch(channel=browser_channel(), headless=True)
