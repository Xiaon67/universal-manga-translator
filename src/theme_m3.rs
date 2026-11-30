use rune::{Icon, color::hex};
use rune_kit::{Kit, PaletteFocus, PaletteSeed};
use std::sync::OnceLock;

static M3_DARK_KIT: OnceLock<Kit> = OnceLock::new();
static M3_LIGHT_KIT: OnceLock<Kit> = OnceLock::new();

/// Returns a Material You (Material 3) tonal palette Kit with expressive radii and tonal elevation.
pub fn material_you_kit(dark: bool) -> &'static Kit {
    if dark {
        M3_DARK_KIT.get_or_init(|| build_m3_kit(true))
    } else {
        M3_LIGHT_KIT.get_or_init(|| build_m3_kit(false))
    }
}

fn build_m3_kit(dark: bool) -> Kit {
    let seed = if dark {
        PaletteSeed {
            bg: hex("#141218").unwrap(),      // M3 Surface Dark
            fg: hex("#E6E0E9").unwrap(),      // M3 On-Surface Dark
            accent: hex("#D0BCFF").unwrap(),  // M3 Primary Lavender
        }
    } else {
        PaletteSeed {
            bg: hex("#FEF7FF").unwrap(),      // M3 Surface Light
            fg: hex("#1D1B20").unwrap(),      // M3 On-Surface Light
            accent: hex("#6750A4").unwrap(),  // M3 Primary Indigo
        }
    };

    let mut k = Kit::from_palette_focus(seed, PaletteFocus::Accent);

    // Smooth Material You tonal surfaces & radii (extra-rounded cards & pill controls)
    k.radius.xs = 6.0;
    k.radius.sm = 10.0;
    k.radius.md = 14.0;
    k.radius.lg = 20.0;
    k.radius.xl = 28.0;

    if dark {
        k.c.layer_01 = hex("#1D1B20").unwrap(); // surfaceContainerLow
        k.c.layer_02 = hex("#211F26").unwrap(); // surfaceContainer
        k.c.layer_03 = hex("#2B2930").unwrap(); // surfaceContainerHigh
        k.c.layer_04 = hex("#36343B").unwrap(); // surfaceContainerHighest
        k.c.surface_base = k.c.layer_02;
        k.c.surface_weak = k.c.layer_01;
        k.c.surface_raised = k.c.layer_03;
        k.c.surface_raised_base = k.c.layer_02;
        k.c.surface_raised_hover = k.c.layer_04;
        k.c.bg_button_neutral = k.c.layer_03;
        k.c.border_weak = hex("#49454F").unwrap().alpha(0.55);
        k.c.border_base = hex("#49454F").unwrap().alpha(0.75);
        k.c.border_active = hex("#D0BCFF").unwrap().alpha(0.65);
        k.c.text_accent = hex("#D0BCFF").unwrap();
        k.c.bg_accent = hex("#D0BCFF").unwrap(); // High-contrast M3 Primary Lavender (pairs with text_contrast)
        k.c.submit_fg = hex("#EADDFF").unwrap(); // M3 On-Primary Container
        k.c.bg_contrast = hex("#D0BCFF").unwrap();
        k.c.text_contrast = hex("#381E72").unwrap();
        k.c.text_invert_strong = hex("#381E72").unwrap();
        k.c.contrast_hover = hex("#381E72").unwrap().alpha(0.10);
        k.c.contrast_pressed = hex("#381E72").unwrap().alpha(0.18);
        k.c.knob_on = hex("#381E72").unwrap();
        k.c.success.fg = hex("#A6F2B8").unwrap();
        k.c.success.bg = hex("#183823").unwrap();
        k.c.success.border = hex("#58C97E").unwrap().alpha(0.45);
        k.c.warning.fg = hex("#FFD599").unwrap();
        k.c.warning.bg = hex("#3B2B14").unwrap();
        k.c.warning.border = hex("#F4B254").unwrap().alpha(0.45);
        k.c.danger.fg = hex("#FFB4AB").unwrap();
        k.c.danger.bg = hex("#4A1818").unwrap();
        k.c.danger.border = hex("#F28B82").unwrap().alpha(0.55);
    }

    // Use Fonts & Type defaults from opencode if needed, keeping existing Kit::from_palette_focus typography
    k
}

pub static ICON_APP_MARK: Icon = Icon {
    name: "umt-mark",
    view: 24.0,
    body: r#"<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v7A2.5 2.5 0 0 1 17.5 15H10l-4.2 3.4A.6.6 0 0 1 4.8 18v-3H6.5A2.5 2.5 0 0 1 4 12.5v-7Z" fill="currentColor" fill-opacity="0.22" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M8.5 7.5h7M12 6v1.5M9.5 11.5c1.3 0 3.2-1.3 4.2-4M10.8 8.8c.9 1.4 2.1 2.4 3.5 3" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>"#,
};

pub static ICON_POWER: Icon = Icon {
    name: "power",
    view: 20.0,
    body: r#"<path d="M10 3v6.5M6.2 5.3a6 6 0 1 0 7.6 0" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>"#,
};

pub static ICON_FOLDER: Icon = Icon {
    name: "folder",
    view: 20.0,
    body: r#"<path d="M2.8 5.5A1.8 1.8 0 0 1 4.6 3.7h3.2l1.6 1.8h6a1.8 1.8 0 0 1 1.8 1.8v7.2a1.8 1.8 0 0 1-1.8 1.8H4.6a1.8 1.8 0 0 1-1.8-1.8V5.5Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>"#,
};

pub static ICON_BROWSER: Icon = Icon {
    name: "browser",
    view: 20.0,
    body: r#"<circle cx="10" cy="10" r="7.2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M2.8 10h14.4M10 2.8a11 11 0 0 1 0 14.4M10 2.8a11 11 0 0 0 0 14.4" fill="none" stroke="currentColor" stroke-width="1.4"/>"#,
};

pub static ICON_SPARK: Icon = Icon {
    name: "spark",
    view: 20.0,
    body: r#"<path d="M10 2.5 11.8 8.2 17.5 10 11.8 11.8 10 17.5 8.2 11.8 2.5 10 8.2 8.2Z" fill="currentColor"/>"#,
};

pub static ICON_GPU: Icon = Icon {
    name: "gpu",
    view: 20.0,
    body: r#"<rect x="4" y="4" width="12" height="12" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.6"/><rect x="7.5" y="7.5" width="5" height="5" rx="1" fill="currentColor" fill-opacity="0.4" stroke="currentColor" stroke-width="1.3"/><path d="M7.5 2v2M12.5 2v2M7.5 16v2M12.5 16v2M2 7.5h2M2 12.5h2M16 7.5h2M16 12.5h2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>"#,
};

pub static ICON_TRANSLATE: Icon = Icon {
    name: "translate",
    view: 20.0,
    body: r#"<path d="M3.5 5.5h8M7.5 3.5v2M5 5.5c.4 3 2.1 5.4 4.8 7M9.6 5.5c-.6 2.8-2.3 5.2-4.8 6.8" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="m11.5 16.5 2.8-7 2.8 7M12.3 14.3h4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>"#,
};
