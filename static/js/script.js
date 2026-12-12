/**
 * AI Video Summarizer and Quiz Generator - Client UI & Appearance Script
 * Handles Appearance (Light/Dark/Auto + 4 Accent Presets), Navigation, and Toast Feedback
 */

const ACCENT_PRESETS = {
    royalblue: {
        label: 'Royal Blue',
        light: { primary: '#2457D6', hover: '#1C45AD', onPrimary: '#FFFFFF' },
        dark:  { primary: '#6E9BFF', hover: '#8DB0FF', onPrimary: '#0B1220' }
    },
    teal: {
        label: 'Teal',
        light: { primary: '#0C7A6F', hover: '#085E55', onPrimary: '#FFFFFF' },
        dark:  { primary: '#3CC9B2', hover: '#62D8C4', onPrimary: '#0B1220' }
    },
    violet: {
        label: 'Violet',
        light: { primary: '#6246D8', hover: '#4E35B6', onPrimary: '#FFFFFF' },
        dark:  { primary: '#A594FF', hover: '#BFB2FF', onPrimary: '#0B1220' }
    },
    slate: {
        label: 'Slate',
        light: { primary: '#2F3B4D', hover: '#202937', onPrimary: '#FFFFFF' },
        dark:  { primary: '#A8B8CF', hover: '#C2CEE0', onPrimary: '#0B1220' }
    }
};

function prefersReducedMotion() {
    return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function readStoredAppearance() {
    let mode = 'auto';
    let accent = 'royalblue';
    try {
        mode = localStorage.getItem('app_theme_mode') || 'auto';
        accent = localStorage.getItem('app_theme_accent') || 'royalblue';
    } catch (e) {}
    if (!['light', 'dark', 'auto'].includes(mode)) mode = 'auto';
    if (!ACCENT_PRESETS[accent]) accent = 'royalblue';
    return { mode, accent };
}

function applyAppearance(mode, accent) {
    const htmlEl = document.documentElement;
    const osDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const resolvedTheme = (mode === 'auto') ? (osDark ? 'dark' : 'light') : mode;
    const preset = ACCENT_PRESETS[accent] || ACCENT_PRESETS.royalblue;
    const palette = preset[resolvedTheme];

    htmlEl.setAttribute('data-theme', resolvedTheme);
    htmlEl.setAttribute('data-mode', mode);
    htmlEl.setAttribute('data-accent', accent);
    htmlEl.style.setProperty('--primary', palette.primary);
    htmlEl.style.setProperty('--primary-hover', palette.hover);
    htmlEl.style.setProperty('--on-primary', palette.onPrimary);
    htmlEl.style.setProperty('--focus-ring', resolvedTheme === 'dark' ? palette.hover : palette.primary);

    document.querySelectorAll('.mode-btn[data-mode]').forEach((btn) => {
        const isCurrent = btn.getAttribute('data-mode') === mode;
        btn.classList.toggle('active', isCurrent);
        btn.setAttribute('aria-pressed', String(isCurrent));
    });

    document.querySelectorAll('.swatch-btn[data-accent]').forEach((btn) => {
        const isCurrent = btn.getAttribute('data-accent') === accent;
        btn.classList.toggle('active', isCurrent);
        btn.setAttribute('aria-pressed', String(isCurrent));
    });
}

document.addEventListener('DOMContentLoaded', () => {
    initAppearanceMenu();
    initMobileNav();
    initFlashMessages();
});

function initAppearanceMenu() {
    const toggleBtn = document.getElementById('appearanceToggle');
    const popover = document.getElementById('appearancePopover');
    const state = readStoredAppearance();
    applyAppearance(state.mode, state.accent);

    if (window.matchMedia) {
        const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
        const onOsChange = () => {
            const current = readStoredAppearance();
            if (current.mode === 'auto') {
                applyAppearance('auto', current.accent);
            }
        };
        if (mediaQuery.addEventListener) {
            mediaQuery.addEventListener('change', onOsChange);
        } else if (mediaQuery.addListener) {
            mediaQuery.addListener(onOsChange);
        }
    }

    if (toggleBtn && popover) {
        toggleBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const isOpen = popover.classList.toggle('open');
            toggleBtn.setAttribute('aria-expanded', String(isOpen));
        });

        popover.addEventListener('click', (e) => e.stopPropagation());

        document.addEventListener('click', () => {
            popover.classList.remove('open');
            toggleBtn.setAttribute('aria-expanded', 'false');
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && popover.classList.contains('open')) {
                popover.classList.remove('open');
                toggleBtn.setAttribute('aria-expanded', 'false');
                toggleBtn.focus();
            }
        });
    }

    document.querySelectorAll('.mode-btn[data-mode]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const nextMode = btn.getAttribute('data-mode');
            const current = readStoredAppearance();
            try { localStorage.setItem('app_theme_mode', nextMode); } catch (e) {}
            applyAppearance(nextMode, current.accent);
        });
    });

    document.querySelectorAll('.swatch-btn[data-accent]').forEach((btn) => {
        btn.addEventListener('click', () => {
            const nextAccent = btn.getAttribute('data-accent');
            const current = readStoredAppearance();
            try { localStorage.setItem('app_theme_accent', nextAccent); } catch (e) {}
            applyAppearance(current.mode, nextAccent);
        });
    });
}

function initMobileNav() {
    const hamburger = document.getElementById('navHamburger');
    const navLinks = document.getElementById('navLinks');

    if (hamburger && navLinks) {
        hamburger.addEventListener('click', (e) => {
            e.stopPropagation();
            const isOpen = navLinks.classList.toggle('show');
            hamburger.setAttribute('aria-expanded', String(isOpen));
        });

        document.addEventListener('click', (e) => {
            if (!hamburger.contains(e.target) && !navLinks.contains(e.target)) {
                navLinks.classList.remove('show');
                hamburger.setAttribute('aria-expanded', 'false');
            }
        });

        navLinks.querySelectorAll('a').forEach((link) => {
            link.addEventListener('click', () => {
                navLinks.classList.remove('show');
                hamburger.setAttribute('aria-expanded', 'false');
            });
        });
    }
}

function initFlashMessages() {
    document.querySelectorAll('.flash-message').forEach((flash) => {
        setTimeout(() => {
            flash.style.opacity = '0';
            setTimeout(() => flash.remove(), 220);
        }, 4500);
    });
}

function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute('content') : '';
}

function showToast(message, type = 'info') {
    document.querySelectorAll('.toast').forEach((el) => el.remove());

    const iconSvg = type === 'success'
        ? '<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>'
        : (type === 'error'
            ? '<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
            : '<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>');

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.setAttribute('role', 'status');
    toast.setAttribute('aria-live', 'polite');

    const iconWrap = document.createElement('span');
    iconWrap.innerHTML = iconSvg;
    const msgSpan = document.createElement('span');
    msgSpan.textContent = message;
    toast.appendChild(iconWrap);
    toast.appendChild(msgSpan);

    document.body.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add('toast-show'));

    setTimeout(() => {
        toast.classList.remove('toast-show');
        setTimeout(() => toast.remove(), 220);
    }, 3000);
}
