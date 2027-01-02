// Pan-and-zoom lightbox for Mermaid diagrams.

(() => {
    const MIN_SCALE = 0.2;
    const MAX_SCALE = 8.0;
    let overlay = null;
    let viewport = null;
    let stage = null;
    let zoomLabel = null;
    let scale = 1;
    let tx = 0;
    let ty = 0;
    let naturalW = 0;
    let naturalH = 0;
    let dragging = false;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragOriginTx = 0;
    let dragOriginTy = 0;
    let prevOverflow = '';

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

    const applyTransform = () => {
        if (!stage) return;
        stage.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
        if (zoomLabel) {
            zoomLabel.textContent = `${Math.round(scale * 100)}%`;
        }
    };

    const fitToViewport = () => {
        if (!viewport || !naturalW || !naturalH) return;
        const pad = 48;
        const vw = Math.max(100, viewport.clientWidth - pad * 2);
        const vh = Math.max(100, viewport.clientHeight - pad * 2);
        scale = clamp(Math.min(vw / naturalW, vh / naturalH), MIN_SCALE, MAX_SCALE);
        tx = (viewport.clientWidth - naturalW * scale) * 0.5;
        ty = (viewport.clientHeight - naturalH * scale) * 0.5;
        applyTransform();
    };

    const resetOneToOne = () => {
        if (!viewport || !naturalW || !naturalH) return;
        scale = 1;
        tx = (viewport.clientWidth - naturalW) * 0.5;
        ty = (viewport.clientHeight - naturalH) * 0.5;
        applyTransform();
    };

    const zoomAt = (factor, clientX, clientY) => {
        if (!viewport) return;
        const rect = viewport.getBoundingClientRect();
        const px = clientX - rect.left;
        const py = clientY - rect.top;
        const next = clamp(scale * factor, MIN_SCALE, MAX_SCALE);
        const ratio = next / scale;
        tx = px - (px - tx) * ratio;
        ty = py - (py - ty) * ratio;
        scale = next;
        applyTransform();
    };

    const closeLightbox = () => {
        if (!overlay || !overlay.classList.contains('open')) return;
        overlay.classList.remove('open');
        stage.textContent = '';
        document.body.style.overflow = prevOverflow;
        dragging = false;
        viewport.classList.remove('dragging');
    };

    const ensureOverlay = () => {
        if (overlay) return;
        overlay = document.createElement('div');
        overlay.className = 'vkraw-lightbox';
        overlay.setAttribute('role', 'dialog');
        overlay.setAttribute('aria-modal', 'true');
        overlay.setAttribute('aria-label', 'Mermaid diagram viewer');

        const bar = document.createElement('div');
        bar.className = 'vkraw-lightbox-bar';

        const mkBtn = (label, title, onClick) => {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'vkraw-lightbox-btn';
            b.textContent = label;
            b.title = title;
            b.addEventListener('click', (e) => {
                e.stopPropagation();
                onClick();
            });
            return b;
        };

        const zoomCenter = (f) => {
            const rect = viewport.getBoundingClientRect();
            zoomAt(f, rect.left + rect.width * 0.5, rect.top + rect.height * 0.5);
        };

        zoomLabel = document.createElement('span');
        zoomLabel.className = 'vkraw-lightbox-zoom';
        zoomLabel.textContent = '100%';

        const sep1 = document.createElement('span');
        sep1.className = 'vkraw-lightbox-sep';
        const sep2 = document.createElement('span');
        sep2.className = 'vkraw-lightbox-sep';

        bar.append(
            mkBtn('−', 'Zoom out (-)', () => zoomCenter(1 / 1.25)),
            zoomLabel,
            mkBtn('+', 'Zoom in (+)', () => zoomCenter(1.25)),
            sep1,
            mkBtn('Fit', 'Fit diagram to screen (F)', fitToViewport),
            mkBtn('1:1', 'Actual size (1)', resetOneToOne),
            sep2,
            mkBtn('×', 'Close (Esc)', closeLightbox)
        );

        viewport = document.createElement('div');
        viewport.className = 'vkraw-lightbox-viewport';

        stage = document.createElement('div');
        stage.className = 'vkraw-lightbox-stage';
        viewport.appendChild(stage);

        const hint = document.createElement('div');
        hint.className = 'vkraw-lightbox-hint';
        hint.textContent = 'Drag to pan · Scroll to zoom · Double-click or F to fit · Esc to close';

        overlay.append(bar, viewport, hint);
        document.body.appendChild(overlay);

        viewport.addEventListener(
            'wheel',
            (e) => {
                e.preventDefault();
                const factor = Math.exp(-e.deltaY * 0.0018);
                zoomAt(factor, e.clientX, e.clientY);
            },
            { passive: false }
        );

        viewport.addEventListener('pointerdown', (e) => {
            if (e.button !== 0 && e.button !== 1) return;
            e.preventDefault();
            dragging = true;
            dragStartX = e.clientX;
            dragStartY = e.clientY;
            dragOriginTx = tx;
            dragOriginTy = ty;
            viewport.classList.add('dragging');
            viewport.setPointerCapture(e.pointerId);
        });

        viewport.addEventListener('pointermove', (e) => {
            if (!dragging) return;
            tx = dragOriginTx + (e.clientX - dragStartX);
            ty = dragOriginTy + (e.clientY - dragStartY);
            applyTransform();
        });

        const endDrag = (e) => {
            if (!dragging) return;
            dragging = false;
            viewport.classList.remove('dragging');
            if (e && e.pointerId !== undefined && viewport.hasPointerCapture(e.pointerId)) {
                viewport.releasePointerCapture(e.pointerId);
            }
        };
        viewport.addEventListener('pointerup', endDrag);
        viewport.addEventListener('pointercancel', endDrag);

        viewport.addEventListener('dblclick', (e) => {
            e.preventDefault();
            fitToViewport();
        });

        window.addEventListener('keydown', (e) => {
            if (!overlay || !overlay.classList.contains('open')) return;
            if (e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                closeLightbox();
            } else if (e.key === 'f' || e.key === 'F' || e.key === '0') {
                e.preventDefault();
                e.stopPropagation();
                fitToViewport();
            } else if (e.key === '1') {
                e.preventDefault();
                e.stopPropagation();
                resetOneToOne();
            } else if (e.key === '+' || e.key === '=') {
                e.preventDefault();
                e.stopPropagation();
                zoomCenter(1.25);
            } else if (e.key === '-' || e.key === '_') {
                e.preventDefault();
                e.stopPropagation();
                zoomCenter(1 / 1.25);
            }
        }, true);
    };

    const cloneSvgWithUniqueIds = (srcSvg) => {
        const clone = srcSvg.cloneNode(true);
        const idMap = new Map();
        const prefix = `lb-${Math.random().toString(36).slice(2, 7)}-`;

        const nodes = [clone, ...clone.querySelectorAll('[id]')];
        for (const el of nodes) {
            const oldId = el.getAttribute('id');
            if (!oldId || idMap.has(oldId)) continue;
            const newId = prefix + oldId;
            idMap.set(oldId, newId);
            el.setAttribute('id', newId);
        }

        if (idMap.size > 0) {
            const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
            const keys = [...idMap.keys()].sort((a, b) => b.length - a.length);
            const urlRe = new RegExp(`url\\((['"]?)#(${keys.map(escapeRe).join('|')})\\1\\)`, 'g');
            const hashRe = new RegExp(`#(${keys.map(escapeRe).join('|')})(?![A-Za-z0-9_-])`, 'g');

            clone.querySelectorAll('style').forEach((st) => {
                st.textContent = st.textContent.replace(hashRe, (_, id) => `#${idMap.get(id)}`);
            });

            const all = [clone, ...clone.querySelectorAll('*')];
            for (const el of all) {
                for (const attr of Array.from(el.attributes)) {
                    let val = attr.value;
                    if (val.includes('url(')) {
                        val = val.replace(urlRe, (_, q, id) => `url(${q}#${idMap.get(id)}${q})`);
                    }
                    if (
                        (attr.name === 'href' || attr.name === 'xlink:href') &&
                        val.startsWith('#') &&
                        idMap.has(val.slice(1))
                    ) {
                        val = `#${idMap.get(val.slice(1))}`;
                    }
                    if (val !== attr.value) {
                        el.setAttribute(attr.name, val);
                    }
                }
            }
        }

        const vb = srcSvg.viewBox && srcSvg.viewBox.baseVal;
        let w = vb && vb.width > 0 ? vb.width : 0;
        let h = vb && vb.height > 0 ? vb.height : 0;
        if (!w || !h) {
            const r = srcSvg.getBoundingClientRect();
            w = r.width || 800;
            h = r.height || 600;
        }
        clone.setAttribute('width', String(w));
        clone.setAttribute('height', String(h));
        clone.style.width = `${w}px`;
        clone.style.height = `${h}px`;
        clone.style.maxWidth = 'none';
        return { clone, w, h };
    };

    const openLightbox = (svg) => {
        ensureOverlay();
        const { clone, w, h } = cloneSvgWithUniqueIds(svg);
        naturalW = w;
        naturalH = h;
        stage.textContent = '';
        stage.appendChild(clone);
        prevOverflow = document.body.style.overflow;
        document.body.style.overflow = 'hidden';
        overlay.classList.add('open');
        fitToViewport();
    };

    const attachDiagram = (container) => {
        if (container.dataset.vkrawLightboxReady === '1') return;
        // Mermaid measures a temporary nested SVG before installing its final child.
        const svg = container.querySelector(':scope > svg');
        if (!svg) return;
        container.dataset.vkrawLightboxReady = '1';

        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'vkraw-mermaid-expand';
        btn.title = 'Open diagram in pan/zoom viewer';
        btn.textContent = '⤢ Expand';
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            openLightbox(svg);
        });
        container.appendChild(btn);

        container.addEventListener('click', (e) => {
            if (e.target.closest('a, button')) return;
            openLightbox(svg);
        });
    };

    const scan = () => {
        document.querySelectorAll('.mermaid').forEach(attachDiagram);
    };

    const start = () => {
        scan();
        const observer = new MutationObserver(scan);
        observer.observe(document.body, { childList: true, subtree: true });
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', start);
    } else {
        start();
    }
})();
