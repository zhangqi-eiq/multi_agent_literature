/* ============================================================
   Shared utilities used across every page.
   - Sidebar collapse toggle (persists in localStorage)
   - Toast notifications
   - Tiny fetch helpers
   ============================================================ */

(function () {
    const sidebar = document.getElementById('sidebar');
    const toggle = document.getElementById('sidebar-toggle');
    const expand = document.getElementById('sidebar-expand');
    const STORAGE_KEY = 'litagent.sidebarCollapsed';

    if (!sidebar || !toggle) return;

    const apply = (collapsed) => {
        document.body.classList.toggle('sidebar-collapsed', collapsed);
        // When expanded, the in-sidebar toggle shows "«" (collapse).
        // When collapsed, it disappears and the floating button takes over
        // with "»" (expand).
        if (toggle) toggle.textContent = '«';
        if (expand) expand.textContent = '»';
        try {
            localStorage.setItem(STORAGE_KEY, collapsed ? '1' : '0');
        } catch (e) {
            // ignore
        }
    };

    try {
        apply(localStorage.getItem(STORAGE_KEY) === '1');
    } catch (e) {
        apply(false);
    }

    toggle.addEventListener('click', () => {
        apply(!document.body.classList.contains('sidebar-collapsed'));
    });

    if (expand) {
        expand.addEventListener('click', () => {
            apply(!document.body.classList.contains('sidebar-collapsed'));
        });
    }
})();

// Toast notifications ----------------------------------------------------
function ensureToastContainer() {
    let box = document.getElementById('toast-container');
    if (!box) {
        box = document.createElement('div');
        box.id = 'toast-container';
        box.className = 'toast-container';
        document.body.appendChild(box);
    }
    return box;
}

window.showToast = function (message, type = 'info', timeout = 3200) {
    const box = ensureToastContainer();
    const el = document.createElement('div');
    el.className = `toast toast-${type}`;
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => {
        el.style.opacity = '0';
        setTimeout(() => el.remove(), 220);
    }, timeout);
};

// Fetch helpers ---------------------------------------------------------
window.fetchJSON = async function (url, options = {}) {
    const init = { ...options };
    init.headers = Object.assign(
        { 'Content-Type': 'application/json', 'Accept': 'application/json' },
        init.headers || {},
    );
    if (init.body && typeof init.body !== 'string') {
        init.body = JSON.stringify(init.body);
    }
    const res = await fetch(url, init);
    let data = null;
    try {
        data = await res.json();
    } catch (e) {
        data = null;
    }
    return { ok: res.ok, status: res.status, data };
};

window.escapeHtml = function (text) {
    if (text === null || text === undefined) return '';
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
};

// KaTeX render hook (M2) ----------------------------------------------------
// KaTeX 走显式 \\(...\\) / \\[...\\] delimiters，chunk 边界安全。
// 自动渲染根节点下所有未渲染的 .math-pending / .katex 容器。
window.renderMath = function (root) {
    if (!window.renderKatex || typeof window.renderKatex !== 'function') {
        return Promise.resolve();
    }
    return window.renderKatex(root || document.body);
};

// // 兼容旧 MathJax 调用：迁移期保留 no-op
// window.__legacyMathJaxHook = function (root) {
//     if (window.MathJax && MathJax.typesetPromise) {
//         try { return MathJax.typesetPromise([root || document.body]); } catch (e) {}
//     }
//     return Promise.resolve();
// };

// KaTeX 渲染函数（暴露给 qa.js / papers.js 等）
//   - 渲染 \[...\]（display）→ <div class="katex-display">，内部 KaTeX HTML
//   - 渲染 \(...\)（inline）→ <span class="katex">，内部 KaTeX HTML
//   - 流式渲染时每次只扫"未渲染"标记（避免重复渲染拖慢）
//   - M2.x：失败元素用 data-katex-retry="1" 标 → katex 真正就绪后再扫一遍
window.renderKatex = function (root) {
    const target = root || document.body;

    // 子集 1：还没渲染（data-katex-pending="true"）
    let pending = target.querySelectorAll('[data-katex-pending="true"]');
    // 子集 2：上次失败但还允许重试（katex 库尚未就绪 / 暂时性错误）
    let retryable = target.querySelectorAll('[data-katex-retry="1"]');

    // KaTeX 库还没就绪 → 把 pending 全部标 retryable，等下次调用
    if (!window.katex) {
        pending.forEach(el => {
            el.setAttribute('data-katex-retry', '1');
            el.removeAttribute('data-katex-pending');
        });
        return _scheduleRetry(target);
    }

    const renderOne = (el) => {
        try {
            const tex = el.textContent || '';
            const display = el.dataset.katexDisplay === 'true';
            const html = window.katex.renderToString(tex, {
                displayMode: display,
                throwOnError: false,
                output: 'html',
            });
            // KaTeX 错误 → 输出含 katex-error / merror 标记；保留原文 + 标 retry
            if (/class="(?:katex-error|merror)"/.test(html)) {
                el.setAttribute('data-katex-retry', '1');
                el.classList.add('katex-render-failed');
                return;
            }
            const wrapper = document.createElement(display ? 'div' : 'span');
            wrapper.className = display ? 'katex-display-wrapper' : 'katex-inline-wrapper';
            wrapper.innerHTML = html;
            el.replaceWith(wrapper);
        } catch (e) {
            // 真异常 → 标 retry，下次再试
            el.setAttribute('data-katex-retry', '1');
            el.classList.add('katex-render-failed');
        }
    };

    pending.forEach(renderOne);
    retryable.forEach(renderOne);
    return _scheduleRetry(target);
};

// M2.x：katex 库加载完成（defer）后，自动重试所有待重试元素
function _scheduleRetry(root) {
    if (!window.katex) {
        // 库未就绪 → 监听 DOMContentLoaded / katex 出现 → 自动重试
        const tryRetry = () => {
            if (window.katex) {
                const retryable = (root || document.body).querySelectorAll('[data-katex-retry="1"]');
                if (retryable.length) window.renderKatex(root);
            } else {
                setTimeout(tryRetry, 200);
            }
        };
        setTimeout(tryRetry, 200);
    }
    return Promise.resolve();
}