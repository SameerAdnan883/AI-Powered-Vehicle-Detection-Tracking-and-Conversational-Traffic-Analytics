"""UI Design System & Light/Dark Theme Readability Verification Tests."""

from pathlib import Path
import re
import tomllib

from streamlit.testing.v1 import AppTest


def _hex_to_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _relative_luminance(hex_color: str) -> float:
    def _chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_chan(c) for c in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_starry_background_completely_removed_and_no_forced_stapp_colors():
    """Verify starry-night background image and forced dark .stApp overrides are removed."""
    app_src = Path("app.py").read_text()
    assert "backgroun_image.jpeg" not in app_src
    assert "_load_background_image_b64" not in app_src
    assert "background-image:" not in app_src
    assert not re.search(r"\.stApp\s*\{", app_src), "Must not override native Streamlit .stApp surface/text"
    assert not re.search(r'section\[data-testid="stSidebar"\]\s*\{', app_src)


def test_streamlit_config_dual_themes_and_wcag_contrast():
    """Verify .streamlit/config.toml keeps static serving and defines high-contrast Dark & Light themes."""
    cfg = tomllib.loads(Path(".streamlit/config.toml").read_text())
    assert cfg["server"]["enableStaticServing"] is True

    dark = cfg["theme"]["dark"]
    light = cfg["theme"]["light"]

    # Primary & card surfaces meet WCAG AAA (>= 7:1) contrast in both modes
    assert _contrast_ratio(dark["textColor"], dark["backgroundColor"]) >= 7.0
    assert _contrast_ratio(dark["textColor"], dark["secondaryBackgroundColor"]) >= 7.0
    assert _contrast_ratio(dark["sidebar"]["textColor"], dark["sidebar"]["backgroundColor"]) >= 7.0

    assert _contrast_ratio(light["textColor"], light["backgroundColor"]) >= 7.0
    assert _contrast_ratio(light["textColor"], light["secondaryBackgroundColor"]) >= 7.0
    assert _contrast_ratio(light["sidebar"]["textColor"], light["sidebar"]["backgroundColor"]) >= 7.0

    # Primary buttons (white label on primaryColor) & table headers meet WCAG AA (>= 4.5:1)
    assert _contrast_ratio("#FFFFFF", light["primaryColor"]) >= 4.5
    assert _contrast_ratio(light["dataframeHeaderTextColor"], light["dataframeHeaderBackgroundColor"]) >= 4.5
    assert _contrast_ratio(dark["dataframeHeaderTextColor"], dark["dataframeHeaderBackgroundColor"]) >= 4.5


def test_canvas_component_adapts_to_streamlit_light_and_dark_themes():
    """Confirm counting_line_canvas frontend responds to Streamlit's theme.base message."""
    html_text = Path("src/components/counting_line_canvas/frontend/index.html").read_text()
    assert "background: transparent;" in html_text
    assert "body.theme-light" in html_text
    assert "event.data.theme" in html_text
    assert 'theme.base === "light"' in html_text


def test_command_center_css_tokens_wcag_contrast_both_modes():
    """Verify custom CSS cards, muted text, and semantic pills meet contrast ratios in Light & Dark modes."""
    # Extract light and dark blocks cleanly from app.py CSS builder source
    app_src = Path("app.py").read_text()
    assert "--vic-surface: #FFFFFF;" in app_src
    assert "--vic-text: #0F172A;" in app_src
    assert "--vic-text-muted: #475569;" in app_src
    assert "--vic-surface: #131D31;" in app_src
    assert "--vic-text: #F8FAFC;" in app_src
    assert "--vic-text-muted: #CBD5E1;" in app_src
    assert "@media (prefers-color-scheme: light)" in app_src

    # Light mode custom surface + status pill contrast
    assert _contrast_ratio("#0F172A", "#FFFFFF") >= 7.0
    assert _contrast_ratio("#475569", "#FFFFFF") >= 4.5
    assert _contrast_ratio("#1E40AF", "#DBEAFE") >= 4.5
    assert _contrast_ratio("#166534", "#DCFCE7") >= 4.5
    assert _contrast_ratio("#92400E", "#FEF3C7") >= 4.5
    assert _contrast_ratio("#991B1B", "#FEE2E2") >= 4.5

    # Dark mode custom surface contrast
    assert _contrast_ratio("#F8FAFC", "#131D31") >= 7.0
    assert _contrast_ratio("#CBD5E1", "#131D31") >= 7.0


def test_full_dashboard_renders_cleanly_in_dark_and_light_modes(monkeypatch):
    """Run AppTest across both Light and Dark st.context.theme values verifying all status indicators & tabs."""
    import streamlit as st

    app_path = Path(__file__).resolve().parent.parent / "app.py"

    for mode in ("dark", "light"):
        class _FakeTheme:
            type = mode

        monkeypatch.setattr(type(st.context), "theme", property(lambda self: _FakeTheme()))

        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        assert not at.exception

        md_all = "\n".join(m.value for m in at.markdown)
        assert "VEHICLE INTELLIGENCE COMMAND CENTER" in md_all
        assert "SYSTEM: OPERATIONAL" in md_all
        assert "MODE: VIDEO MODE" in md_all
        assert "DETECTOR:" in md_all
        assert "TRACKER: BYTETRACK" in md_all
        assert "DB: SQLITE WAL" in md_all
        assert "LLM:" in md_all
        assert "Developed by Sameer Adnan" in md_all
        assert "Contact: +91 8197359747" in md_all

        if mode == "light":
            assert "--vic-surface: #FFFFFF;" in md_all
            assert "--vic-text: #0F172A;" in md_all
        else:
            assert "--vic-surface: #131D31;" in md_all
            assert "--vic-text: #F8FAFC;" in md_all

        # Verify tab labels & Chatbot interaction still operate cleanly
        tab_labels = [t.label for t in at.tabs]
        assert tab_labels == [
            "1. Scene Setup",
            "2. Analytics Overview",
            "3. Tracks & Events",
            "4. Conversational Chatbot",
        ]

        ask_btn = next(b for b in at.button if b.label == "Ask Chatbot")
        q_input = next(t for t in at.text_input if t.label == "Your Question")
        q_input.set_value("How many vehicles were detected?").run()
        ask_btn = next(b for b in at.button if b.label == "Ask Chatbot")
        ask_btn.click().run()
        assert not at.exception
        assert any("**Answer:**" in m.value for m in at.markdown)


def test_minimal_symbol_ui_popovers_dropdowns_and_segmented_controls():
    """Verify minimal command UI uses popovers, dropdowns, segmented bars, and compact sidebar."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # Sidebar dropdowns and brand bar present
    sb_md = "\n".join(m.value for m in at.sidebar.markdown)
    assert "VIC · INPUTS" in sb_md
    assert any(sb.label == "Video Source" for sb in at.sidebar.selectbox)

    # Popovers used for technical details & chatbot presets without main-canvas clutter
    popover_labels = [p.proto.popover.label for p in at.get("popover")]
    assert "Specs" in popover_labels
    assert "Prompts" in popover_labels
    assert "LLM" in popover_labels

    # Segmented control in Tracks & Events works cleanly across views & category filter
    seg_events = next(s for s in at.segmented_control if s.label == "Log Table View")
    seg_events.set_value("🔢 Counting").run()
    assert not at.exception
    cat_dd = next(sb for sb in at.selectbox if sb.label == "Filter Category")
    cat_dd.set_value("car").run()
    assert not at.exception

    # Chatbot Audit popover appears cleanly after answering a question
    q_input = next(t for t in at.text_input if t.label == "Your Question")
    q_input.set_value("How many vehicles were detected?").run()
    ask_btn = next(b for b in at.button if b.label == "Ask Chatbot")
    ask_btn.click().run()
    assert not at.exception
    assert "Audit" in [p.proto.popover.label for p in at.get("popover")]


def test_removed_diagonal_move_buttons_and_clear_crossing_direction_labels():
    """Verify Diagonal/Move buttons are removed and crossing labels reflect perpendicular geometry."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # 1) Diagonal and Move Line buttons/options removed; Reset Line preserved
    btn_labels = [b.label for b in at.button]
    assert "Diagonal" not in btn_labels
    assert "Diagonal Preset" not in btn_labels
    assert "Reset Line" in btn_labels

    tool_radio = next(r for r in at.radio if r.label == "Canvas Interaction Mode")
    assert list(tool_radio.options) == ["╱ Counting Line", "▢ Parking Box"]

    # Direct line-body drag + floating shape affordances present in HTML5 canvas without Move button
    html_text = Path("src/components/counting_line_canvas/frontend/index.html").read_text()
    assert 'dragState.action = "move_line"' in html_text
    assert 'dragState.action = "endpoint_a"' in html_text
    assert "drawActiveToolBadge" in html_text
    assert "COUNTING LINE · DRAG ACROSS ROAD" in html_text
    assert "PARKING BOX · DRAG RECTANGLE" in html_text
    assert "drawHoverGhost" in html_text
    assert "COUNT: A -> B" not in html_text

    # 2) Crossing Direction labels reflect perpendicular barrier crossing (no A->B confusion)
    dir_radio = next(r for r in at.radio if r.label == "Active Flow Direction to Count")
    assert list(dir_radio.options) == ["⤵️ Inbound (Across)", "⤴️ Outbound (Across)"]
    cap_all = "\n".join(c.value for c in at.caption)
    assert "⬇️ Cross Down" in cap_all

    # Rotate line vertically (top->bottom): active green arrow caption updates to Cross Left
    at.session_state["scene_line_current"] = ((0.50, 0.10), (0.50, 0.90))
    at.run()
    assert not at.exception
    cap_vert = "\n".join(c.value for c in at.caption)
    assert "⬅️ Cross Left" in cap_vert
