/* ============================================================
   Q&A page logic.

   - Maintains the chat history client-side.
   - Sends the latest user message + history to /qa/api/ask.
   - When the request accepts text/event-stream it streams the
     delta events into the assistant bubble; otherwise it falls back
     to a single-shot render.
   - Paper picker uses a modal dialog (see #paper-modal in qa.html).

   M2 升级：
   - 真流式：占位气泡 + 闪烁光标；首 delta 替换"正在思考..."
   - rAF 节流的滚动跟随 + 「↓ 跳到底部」按钮
   - decision 事件按 intent 着色（info/success/warn/error）
   - tool 事件显示子步骤进度
   - KaTeX：把 \\(...\\) / \\[...\\] 替换成 data-katex-pending 占位
   ============================================================ */

(function () {
    const $ = (id) => document.getElementById(id);
    const $$ = (sel) => Array.from(document.querySelectorAll(sel));

    const els = {
        thread: $('qa-thread'),
        input: $('qa-input'),
        send: $('qa-send'),
        stop: $('qa-stop'),
        clear: $('clear-chat'),
        banner: $('route-banner'),
        status: $('qa-status'),
    };

    if (!els.thread) return;

    // ----------------------------------------------------------------------
    // M2：rAF 节流的滚动跟随 + ↓ 跳到底部按钮
    // ----------------------------------------------------------------------
    const scrollState = {
        rafId: 0,
        pendingScroll: false,
        userScrolledAway: false,
    };

    function isAtBottom(threshold = 50) {
        if (!els.thread) return true;
        const dist = els.thread.scrollHeight - els.thread.scrollTop - els.thread.clientHeight;
        return dist <= threshold;
    }

    function ensureJumpButton() {
        let btn = document.getElementById('jump-to-bottom');
        if (btn) return btn;
        if (!els.thread) return null;
        btn = document.createElement('button');
        btn.id = 'jump-to-bottom';
        btn.type = 'button';
        btn.className = 'jump-to-bottom';
        btn.title = '跳到底部';
        btn.textContent = '↓';
        btn.addEventListener('click', () => {
            scrollState.userScrolledAway = false;
            scrollState.pendingScroll = true;
            scheduleScroll();
        });
        // 插到 thread 容器外面，方便绝对定位
        els.thread.parentElement.appendChild(btn);
        return btn;
    }

    function updateJumpButton() {
        const btn = ensureJumpButton();
        if (!btn) return;
        if (scrollState.userScrolledAway) {
            btn.classList.add('visible');
        } else {
            btn.classList.remove('visible');
        }
    }

    function scheduleScroll() {
        if (scrollState.rafId) return;
        scrollState.rafId = requestAnimationFrame(() => {
            scrollState.rafId = 0;
            if (els.thread && scrollState.pendingScroll) {
                els.thread.scrollTop = els.thread.scrollHeight;
                scrollState.pendingScroll = false;
            }
        });
    }

    function smartScrollToBottom(force = false) {
        if (!els.thread) return;
        if (force) {
            scrollState.userScrolledAway = false;
            scrollState.pendingScroll = true;
            scheduleScroll();
            updateJumpButton();
            return;
        }
        // 仅在用户已在底部时跟随
        if (!scrollState.userScrolledAway) {
            scrollState.pendingScroll = true;
            scheduleScroll();
        }
        updateJumpButton();
    }

    // 监听 thread 滚动 → 推断 user 是否离开底部
    if (els.thread) {
        els.thread.addEventListener('scroll', () => {
            const atBottom = isAtBottom(50);
            if (!atBottom) {
                scrollState.userScrolledAway = true;
            } else {
                scrollState.userScrolledAway = false;
            }
            updateJumpButton();
        });
    }

    // Phase 4 (2026-09-04): 去掉文献框选；用户输入直接送 agent
    // 历史窗口仍维护（给 agent 当短期上下文），但 target_filenames 永远为空
    const history = [];
    let abortCtrl = null;

    // 暴露给 chat.js（会话切换时同步 in-memory history）
    window.buildMessage = buildMessage;
    window.formatAssistant = formatAssistant;
    window.clearChat = clearHistory;
    window.setHistoryFromDB = (msgs) => {
        history.length = 0;
        msgs.forEach(m => history.push({ role: m.role, content: m.content }));
    };

    // ----------------------------------------------------------------------
    // Direct event listeners (preferred path)
    // ----------------------------------------------------------------------
    if (els.send) els.send.addEventListener('click', send);
    if (els.input) {
        // Phase 4.10: Enter 发送 / Shift+Enter 换行
        els.input.addEventListener('keydown', evt => {
            if (evt.key === 'Enter' && !evt.shiftKey && !evt.isComposing) {
                evt.preventDefault();
                send();
            }
        });
        // Phase 4.10: 自适应高度（1~6 行）
        const autoResize = () => {
            els.input.style.height = 'auto';
            const h = Math.min(els.input.scrollHeight, 160);
            els.input.style.height = h + 'px';
        };
        els.input.addEventListener('input', autoResize);
        // 初始调一次（应对页面刷新残留值）
        setTimeout(autoResize, 0);
    }
    if (els.stop) els.stop.addEventListener('click', () => abortCtrl && abortCtrl.abort());
    if (els.clear) els.clear.addEventListener('click', clearHistory);

    // ----------------------------------------------------------------------
    // Chat helpers
    // ----------------------------------------------------------------------
    function clearHistory() {
        history.length = 0;
        renderThread();
        hideBanner();
    }

    function renderThread() {
        els.thread.innerHTML = '';
        if (history.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'qa-empty';
            empty.innerHTML = '<p>👋 您好！我是文献管理智能体，可以回答您关于文献库中任何论文的问题。</p><p>💡 例如：\'介绍一下所有文献\'、\'哪些论文有开源代码\'、\'详细解释某篇论文\'。</p>';
            els.thread.appendChild(empty);
            return;
        }
        history.forEach(msg => els.thread.appendChild(buildMessage(msg)));
        smartScrollToBottom(true);
        window.renderMath(els.thread);
    }

    function buildMessage(msg) {
        const div = document.createElement('div');
        div.className = `qa-message ${msg.role}`;
        const tag = document.createElement('div');
        tag.className = 'role-tag';
        tag.textContent = msg.role === 'user' ? 'YOU' : 'ASSISTANT';
        const body = document.createElement('div');
        body.className = 'role-body';
        body.innerHTML = msg.role === 'assistant' ? formatAssistant(msg.content) : window.escapeHtml(msg.content);
        div.appendChild(tag);
        div.appendChild(body);
        return div;
    }

    /**
     * M2 + Phase 9: assistant text to HTML.
     * Uses markdown-it (CDN). Sentinels are valid empty HTML tags
     * <x data-cb="N"></x> / <x data-kb="N"></x> / <x data-ki="N"></x>
     * that pass through html:true without escaping.
     * Restored post-render to actual <pre>/<div>/<span>.
     * Source is LLM output (trusted).
     */
    function formatAssistant(text, options) {
        options = options || {};
        const streaming = options.streaming || false;
        const placeholder = options.placeholder || false;
        if (placeholder) {
            return '<span class="thinking-placeholder">正在思考...</span><span class="typing-cursor">▍</span>';
        }
        if (!text) return '';

        const codeBlocks = [];
        let s = String(text).replace(/```([\s\S]+?)```/g, function (m, p) {
            const idx = codeBlocks.length;
            codeBlocks.push(p);
            return ' <x data-cb="' + idx + '"></x> ';
        });

        const katexBlocks = [];
        const katexInlines = [];
        s = s.replace(/\$\$([\s\S]+?)\$\$/g, function (m, tex) {
            const idx = katexBlocks.length;
            katexBlocks.push(tex);
            return ' <x data-kb="' + idx + '"></x> ';
        });
        s = s.replace(/(?<![\\$])\$([^\$\n]+?)\$(?!\$)/g, function (m, tex) {
            const idx = katexInlines.length;
            katexInlines.push(tex);
            return ' <x data-ki="' + idx + '"></x> ';
        });

        if (window.markdownit) {
            const md = window.markdownit({
                html: true,
                linkify: true,
                typographer: false,
                breaks: false,
            });
            s = md.render(s);
        } else {
            s = window.escapeHtml(s);
            s = s.replace(/### (.+)/g, '<h4>$1</h4>');
            s = s.replace(/## (.+)/g, '<h3>$1</h3>');
            s = s.replace(/# (.+)/g, '<h2>$1</h2>');
            s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
            s = s.replace(/\n\n+/g, '</p><p>');
            s = '<p>' + s + '</p>';
        }

        s = s.replace(/<p>\s*<x data-cb="(\d+)"><\/x>\s*<\/p>/g, function (m, i) {
            const code = codeBlocks[Number(i)] || '';
            return '<pre><code>' + window.escapeHtml(code) + '</code></pre>';
        });
        s = s.replace(/<x data-cb="(\d+)"><\/x>/g, function (m, i) {
            const code = codeBlocks[Number(i)] || '';
            return '<pre><code>' + window.escapeHtml(code) + '</code></pre>';
        });

        s = s.replace(/<x data-kb="(\d+)"><\/x>/g, function (m, i) {
            const tex = (katexBlocks[Number(i)] || '').replace(/"/g, '&quot;');
            return '<div class="katex-display" data-katex-pending="true" data-katex-display="true">' + tex + '</div>';
        });
        s = s.replace(/<x data-ki="(\d+)"><\/x>/g, function (m, i) {
            const tex = (katexInlines[Number(i)] || '').replace(/"/g, '&quot;');
            return '<span class="katex-inline" data-katex-pending="true" data-katex-display="false">' + tex + '</span>';
        });

        if (streaming) {
            s += '<span class="typing-cursor">▍</span>';
        }
        return s;
    }
    function hideBanner() {
        if (!els.banner) return;
        els.banner.style.display = 'none';
        els.banner.textContent = '';
        els.banner.className = 'route-banner';
    }

    function showBanner(message, level = 'info') {
        if (!els.banner) return;
        els.banner.style.display = 'block';
        els.banner.textContent = message;
        els.banner.className = `route-banner ${level}`;
    }

    // ----------------------------------------------------------------------
    // M2：banner 颜色按 intent（替代旧的 'info' 单一色）
    // ----------------------------------------------------------------------
    const INTENT_BANNER_LEVEL = {
        retrieval: 'info',     // 蓝
        reading: 'success',    // 绿
        comparison: 'warn',    // 黄
        chitchat: 'info',      // 蓝
        unknown: 'error',      // 红
    };
    const INTENT_LABEL = {
        retrieval: '检索',
        reading: '阅读',
        comparison: '对比',
        chitchat: '闲聊',
        unknown: '未知',
    };

    function showIntentBanner(intent, confidence, reason) {
        const level = INTENT_BANNER_LEVEL[intent] || 'info';
        const label = INTENT_LABEL[intent] || intent;
        const conf = confidence != null ? `（置信度 ${(confidence * 100).toFixed(0)}%）` : '';
        const reasonPart = reason ? ` — ${reason}` : '';
        showBanner(`🔀 路由: ${label}${conf}${reasonPart}`, level);
    }

    function showToolProgress(tool, status, paper, description, error) {
        const icons = {
            reader: '📖',
            code_reader: '💻',
            synthesizer: '🧠',
        };
        const statuses = {
            running: '进行中',
            done: '完成',
            failed: '失败',
        };
        const icon = icons[tool] || '⚙️';
        const stat = statuses[status] || status;
        const paperPart = paper ? `「${paper}」` : '';
        const desc = description ? ` — ${description}` : '';
        const errPart = error ? ` ❌ ${error}` : '';
        showBanner(`${icon} ${tool}${paperPart}: ${stat}${desc}${errPart}`, 'info');
    }

    // ----------------------------------------------------------------------
    async function send() {
        const text = (els.input.value || '').trim();
        if (!text) return;

        history.push({ role: 'user', content: text });
        renderThread();
        els.input.value = '';
        hideBanner();

        const assistantMsg = { role: 'assistant', content: '' };
        history.push(assistantMsg);
        const node = buildMessage(assistantMsg);
        els.thread.appendChild(node);
        const body = node.querySelector('.role-body');
        // M2：先放"正在思考..."占位
        body.innerHTML = formatAssistant('', { placeholder: true });
        smartScrollToBottom(true);

        const payload = {
            user_input: text,
            history: history.slice(0, -2),
            // Phase 4 (2026-09-04): 不再选论文，target_filenames 永远为空
        };
        // M1：注入 conversation_id（来自 chat.js；无则后端会新建）
        if (window.chat && window.chat.getCurrentConvId) {
            payload.conversation_id = window.chat.getCurrentConvId();
        }

        els.send.disabled = true;
        els.stop.disabled = false;
        if (els.status) els.status.textContent = '生成中...';

        abortCtrl = new AbortController();
        let receivedText = false;
        let pendingClarification = null;
        let firstDeltaAt = 0;
        let t0 = performance.now();

        try {
            const res = await fetch('/qa/api/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                body: JSON.stringify(payload),
                signal: abortCtrl.signal,
            });

            if (!res.ok) {
                throw new Error('HTTP ' + res.status);
            }

            const contentType = res.headers.get('content-type') || '';
            if (contentType.includes('text/event-stream')) {
                await readSse(res, evt => {
                    if (evt.type === 'start') {
                        // M1：后端给回的 conversation_id 同步到 chat.js
                        const d = evt.data || {};
                        if (d.conversation_id && window.chat && window.chat.setCurrentConvId) {
                            window.chat.setCurrentConvId(d.conversation_id);
                        }
                        t0 = performance.now();
                    } else if (evt.type === 'decision') {
                        const d = evt.data || {};
                        showIntentBanner(d.intent, d.confidence, d.reason);
                    } else if (evt.type === 'target' && Array.isArray(evt.data) && evt.data.length) {
                        const titles = evt.data.map(p => p.title || p.stem).join('、');
                        showBanner(`📌 已锁定 ${evt.data.length} 篇文献：${titles}`, 'info');
                    } else if (evt.type === 'retrieval_results' && Array.isArray(evt.data)) {
                        showBanner(`🔍 检索到 ${evt.data.length} 篇候选`, 'info');
                    } else if (evt.type === 'plan' && Array.isArray(evt.data)) {
                        showBanner(`📋 计划：${evt.data.length} 步`, 'info');
                    } else if (evt.type === 'tool') {
                        const d = evt.data || {};
                        showToolProgress(d.tool, d.status, d.paper, d.description, d.error);
                    } else if (evt.type === 'clarification' && evt.data && Array.isArray(evt.data.questions)) {
                        pendingClarification = evt.data;
                    } else if (evt.type === 'delta') {
                        if (!firstDeltaAt) firstDeltaAt = performance.now();
                        assistantMsg.content += evt.data;
                        body.innerHTML = formatAssistant(assistantMsg.content, { streaming: true });
                        window.renderMath(body);
                        smartScrollToBottom();
                        receivedText = true;
                    } else if (evt.type === 'error') {
                        const d = evt.data || {};
                        const msg = `⚠ ${d.message || d.code || '生成中断'}`;
                        assistantMsg.content += (assistantMsg.content ? '\n\n' : '') + msg;
                        body.innerHTML = formatAssistant(assistantMsg.content, { streaming: false });
                    } else if (evt.type === 'done') {
                        // M2：去掉打字机光标
                        body.innerHTML = formatAssistant(assistantMsg.content, { streaming: false });
                        window.renderMath(body);
                        // M1：刷新侧栏（标题已更新）
                        if (window.chat && window.chat.loadList) {
                            window.chat.loadList();
                        }
                        if (firstDeltaAt) {
                            console.log(`[QA] 首字延迟：${(firstDeltaAt - t0).toFixed(0)}ms`);
                        }
                    }
                });
            } else {
                const data = await res.json();
                if (data.decision) {
                    showIntentBanner(data.decision.intent, data.decision.confidence, data.decision.reason);
                }
                if (Array.isArray(data.target_papers) && data.target_papers.length) {
                    const titles = data.target_papers.map(p => p.title).join('、');
                    showBanner(`📌 已锁定 ${data.target_papers.length} 篇文献：${titles}`, 'info');
                }
                assistantMsg.content = data.reply || '';
                body.innerHTML = formatAssistant(assistantMsg.content, { streaming: false });
                if (data.awaiting_clarification && Array.isArray(data.awaiting_clarification.questions)) {
                    pendingClarification = data.awaiting_clarification;
                }
                receivedText = true;
            }
        } catch (err) {
            assistantMsg.content = `⚠ 请求失败：${err.message || err}`;
            body.innerHTML = formatAssistant(assistantMsg.content, { streaming: false });
        } finally {
            if (!receivedText && !assistantMsg.content) {
                assistantMsg.content = '（无回复）';
                body.innerHTML = formatAssistant(assistantMsg.content, { streaming: false });
            }
            // 渲染澄清表单（如有）
            if (pendingClarification) {
                const formEl = buildClarificationForm(pendingClarification, (answers) => {
                    history.pop(); // 移除刚 push 的 assistant 占位
                    history.pop(); // 移除 user 这条
                    history.push({ role: 'user', content: text });
                    askWithClarifications(text, answers);
                });
                body.appendChild(formEl);
                smartScrollToBottom();
            } else {
                els.send.disabled = false;
                els.stop.disabled = true;
            }
            if (els.status) els.status.textContent = '按 Enter + Shift 换行，按 Enter 发送。';
            window.renderMath(els.thread);
            scrollState.userScrolledAway = false;
            updateJumpButton();
            abortCtrl = null;
        }
    }

    // 带 clarifications 重发
    async function askWithClarifications(originalText, answers) {
        const newAssistant = { role: 'assistant', content: '（根据您的澄清继续生成...）' };
        history.push(newAssistant);
        const node = buildMessage(newAssistant);
        els.thread.appendChild(node);
        const body = node.querySelector('.role-body');
        body.innerHTML = formatAssistant(newAssistant.content);
        els.thread.scrollTop = els.thread.scrollHeight;

        els.send.disabled = true;
        if (els.status) els.status.textContent = '根据澄清生成中...';

        abortCtrl = new AbortController();
        try {
            const res = await fetch('/qa/api/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
                body: JSON.stringify({
                    user_input: originalText,
                    history: history.slice(0, -2),
                    clarifications: answers,
                    conversation_id: (window.chat && window.chat.getCurrentConvId) ? window.chat.getCurrentConvId() : null,
                }),
                signal: abortCtrl.signal,
            });
            if (!res.ok) throw new Error('HTTP ' + res.status);
            const contentType = res.headers.get('content-type') || '';
            if (contentType.includes('text/event-stream')) {
                let buf = '';
                await readSse(res, evt => {
                    if (evt.type === 'start') {
                        const d = evt.data || {};
                        if (d.conversation_id && window.chat && window.chat.setCurrentConvId) {
                            window.chat.setCurrentConvId(d.conversation_id);
                        }
                    } else if (evt.type === 'delta') {
                        buf += evt.data;
                        newAssistant.content = buf;
                        body.innerHTML = formatAssistant(buf);
                        els.thread.scrollTop = els.thread.scrollHeight;
                    } else if (evt.type === 'decision') {
                        const d = evt.data || {};
                        showBanner(`🔄 路由: ${d.decision || '?'}（${d.reason || ''}）`, 'info');
                    } else if (evt.type === 'done') {
                        if (window.chat && window.chat.loadList) window.chat.loadList();
                    }
                });
            } else {
                const data = await res.json();
                newAssistant.content = data.reply || '（无回复）';
                body.innerHTML = formatAssistant(newAssistant.content);
                if (data.conversation_id && window.chat && window.chat.setCurrentConvId) {
                    window.chat.setCurrentConvId(data.conversation_id);
                }
            }
            window.renderMath(body);
            if (window.chat && window.chat.loadList) window.chat.loadList();
        } catch (err) {
            newAssistant.content = `⚠ 请求失败：${err.message || err}`;
            body.innerHTML = formatAssistant(newAssistant.content);
        } finally {
            els.send.disabled = false;
            els.stop.disabled = true;
            if (els.status) els.status.textContent = '按 Enter + Shift 换行，按 Enter 发送。';
            abortCtrl = null;
        }
    }

    function buildClarificationForm(clarification, onSubmit) {
        const wrapper = document.createElement('form');
        wrapper.className = 'clarification-form';
        wrapper.innerHTML = `<h4>🤔 需要您补充信息</h4>`;

        const answers = {};

        (clarification.questions || []).forEach((q, idx) => {
            const id = q.id || `q${idx}`;
            const block = document.createElement('div');
            block.className = 'clar-field';
            const label = document.createElement('label');
            label.textContent = q.label || q.id;
            block.appendChild(label);

            if (q.type === 'select') {
                const multi = !!q.multi;
                if (multi) {
                    const hint = document.createElement('p');
                    hint.className = 'help-text';
                    hint.textContent = '（可多选）';
                    block.appendChild(hint);
                }
                const opts = q.options || [];
                const map = q.value_map || null;
                opts.forEach((opt, i) => {
                    const row = document.createElement('label');
                    row.className = 'clar-option';
                    const input = document.createElement('input');
                    input.type = multi ? 'checkbox' : 'radio';
                    input.name = id;
                    input.value = map ? map[i] : opt;
                    if (i === 0 && !multi) input.required = true;
                    const span = document.createElement('span');
                    span.textContent = opt;
                    row.appendChild(input);
                    row.appendChild(span);
                    block.appendChild(row);
                });
                answers[id] = multi ? [] : '';
                block.addEventListener('change', () => {
                    const checked = Array.from(block.querySelectorAll('input:checked'));
                    if (multi) answers[id] = checked.map(c => c.value);
                    else answers[id] = checked[0]?.value || '';
                });
            } else if (q.type === 'text') {
                const input = document.createElement('textarea');
                input.name = id;
                input.placeholder = q.placeholder || '';
                input.rows = 2;
                block.appendChild(input);
                answers[id] = '';
                input.addEventListener('input', () => { answers[id] = input.value; });
            }
            wrapper.appendChild(block);
        });

        const actions = document.createElement('div');
        actions.className = 'clar-actions';
        const btn = document.createElement('button');
        btn.type = 'submit';
        btn.className = 'btn btn-primary';
        btn.textContent = '提交并继续';
        actions.appendChild(btn);
        wrapper.appendChild(actions);

        wrapper.addEventListener('submit', (e) => {
            e.preventDefault();
            // 过滤空 answer
            const filtered = {};
            for (const [k, v] of Object.entries(answers)) {
                if (v === '' || (Array.isArray(v) && v.length === 0)) continue;
                filtered[k] = v;
            }
            // M3 P1-3：整张表单锁定（禁用所有 input + 显示 spinner），防止双击重复提交
            wrapper.classList.add('is-loading');
            wrapper.querySelectorAll('input, textarea, select, button').forEach(el => {
                el.disabled = true;
            });
            btn.textContent = '⏳ 提交中...';
            onSubmit(filtered);
        });

        return wrapper;
    }

    async function readSse(res, onEvent) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            let idx;
            while ((idx = buffer.indexOf('\n\n')) >= 0) {
                const raw = buffer.slice(0, idx);
                buffer = buffer.slice(idx + 2);
                const line = raw.split('\n').find(l => l.startsWith('data: '));
                if (!line) continue;
                try {
                    onEvent(JSON.parse(line.slice(6)));
                } catch (e) {
                    // ignore malformed events
                }
            }
        }
    }
})();