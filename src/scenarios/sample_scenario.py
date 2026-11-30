"""Sample Playwright scenario demonstrating the external script contract.

Usage contract:
    Every external scenario script must define:
        async def run_scenario(page: Page, logger: ScenarioLogger) -> None

Recommended demo URL for this sample:
    https://demo.playwright.dev/todomvc/
"""

from __future__ import annotations

from playwright.async_api import Page

from src.recorder import ScenarioLogger


async def run_scenario(page: Page, logger: ScenarioLogger) -> None:
    """Walk through a multi-step web app demo (navigate, input, click, scroll, highlight)."""
    # 1. Opening shot
    await page.wait_for_timeout(800)
    await logger.log(
        action_type="navigate",
        description="アプリを起動し、シンプルなメイン画面を表示",
    )

    # Check if we are on the Playwright TodoMVC demo page; otherwise run a generic showcase.
    todo_input = page.locator("input.new-todo")
    if await todo_input.count() > 0:
        # 2. Input interaction with focus_box targeting the input field
        await todo_input.click()
        await todo_input.type("PR動画の自動生成パイプラインを公開", delay=55)
        await logger.log(
            action_type="input",
            description="直感的なフォームからタスクを素早く入力",
            selector="input.new-todo",
        )
        await page.keyboard.press("Enter")
        await page.wait_for_timeout(500)

        await todo_input.type("日本語字幕とBGMを自動合成", delay=45)
        await page.keyboard.press("Enter")
        await page.wait_for_timeout(450)

        await todo_input.type("SNS向けに1080p動画をワンクリック出力", delay=45)
        await page.keyboard.press("Enter")
        await page.wait_for_timeout(600)

        # 3. Click interaction (complete first item)
        first_toggle = page.locator(".todo-list li .toggle").first
        await first_toggle.click()
        await page.wait_for_timeout(600)
        await logger.log(
            action_type="click",
            description="ワンクリックで完了ステータスを即時反映",
            selector=".todo-list li:first-child",
        )

        # 4. Smooth scroll showcase
        await logger.smooth_scroll(y_delta=180, duration_ms=800)
        await page.wait_for_timeout(400)
        await logger.log(
            action_type="scroll",
            description="一覧とフィルターをスムーズに確認",
            selector=".footer",
        )

        # 5. Climax / result highlight
        await logger.smooth_scroll(y_delta=-180, duration_ms=700)
        await page.wait_for_timeout(700)
        await logger.log(
            action_type="highlight",
            description="必要なタスクが一目で整理された完成画面",
            selector=".todoapp",
        )
        await page.wait_for_timeout(1200)
        return

    # Generic fallback flow for arbitrary public websites
    await page.wait_for_timeout(700)
    await logger.smooth_scroll(y_delta=450, duration_ms=900)
    await page.wait_for_timeout(600)
    await logger.log(
        action_type="scroll",
        description="主要コンテンツと機能をスクロールして紹介",
    )

    await logger.smooth_scroll(y_delta=450, duration_ms=900)
    await page.wait_for_timeout(600)
    await logger.log(
        action_type="wait",
        description="詳細なビジュアルと操作感をじっくり表示",
    )

    await logger.smooth_scroll(y_delta=-900, duration_ms=900)
    await page.wait_for_timeout(800)
    await logger.log(
        action_type="highlight",
        description="トップセクションへ戻り、全体の魅力をアピール",
        selector="h1, header, main",
    )
    await page.wait_for_timeout(1200)
