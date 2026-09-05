/* ============================================================
   chat.js — 会话侧栏 + DB 持久化（M1.a/b/c）

   职责：
     - 启动时从 localStorage 读最近 conv_id，没有就建一个
     - 拉 GET /qa/api/conversations 渲染侧栏
     - 点击会话 → 加载 messages 到 qa-thread（委托 qa.js 的 buildMessage）
     - 新对话 → POST /qa/api/conversations → 切换
     - 已归档会话切换显示
     - 收到 SSE start 事件时同步 currentConvId

   依赖：
     - qa.js 提供 window.buildMessage / window.formatAssistant / window.renderMath
       （保持现状不重写）
     - fetchJSON / escapeHtml 在 main.js 里全局提供

   持久化：
     - localStorage.conversation_id：最近一次的会话 id
     - Q16：IndexedDB 老数据保留只读（qa.js 不再写 IndexedDB）
   ============================================================ */
(function () {
    const $ = (id) => document.getElementById(id);

    const els = {
        sidebar: $('conv-sidebar'),
        list: $('conv-list'),
        newBtn: $('new-conv-btn'),
        archivedBtn: $('show-archived-btn'),
    };
    if (!els.sidebar) return;  // qa.html 没渲染侧栏就退出

    let currentConvId = null;
    let showArchived = false;

    // ------------------------------------------------------------------
    // 工具
    // ------------------------------------------------------------------
    function escapeHtml(s) {
        if (window.escapeHtml) return window.escapeHtml(s);
        return (s == null ? '' : String(s))
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    }

    function fmtTimeShort(iso) {
        if (!iso) return '';
        try {
            const d = new Date(iso);
            const now = new Date();
            const sameDay = d.toDateString() === now.toDateString();
            if (sameDay) return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            return d.toLocaleDateString();
        } catch (e) { return ''; }
    }

    async function fetchJSON(url, opts = {}) {
        if (window.fetchJSON) return window.fetchJSON(url, opts);
        const r = await fetch(url, Object.assign({
            headers: { 'Content-Type': 'application/json' },
            credentials: 'same-origin',
        }, opts));
        const data = await r.json().catch(() => ({ ok: false, message: '非 JSON' }));
        if (!r.ok || data.ok === false) throw new Error(data.message || ('HTTP ' + r.status));
        return data;
    }

    // ------------------------------------------------------------------
    // 拉会话列表
    // ------------------------------------------------------------------
    async function loadList() {
        try {
            const qs = showArchived ? '?include_archived=true' : '';
            const data = await fetchJSON('/qa/api/conversations' + qs);
            renderList(data.conversations || []);
        } catch (e) {
            els.list.innerHTML = `<li class="conv-empty" style="color:#c00;">⚠ ${escapeHtml(e.message)}</li>`;
        }
    }

    function renderList(convs) {
        if (convs.length === 0) {
            els.list.innerHTML = `<li class="conv-empty">${showArchived ? '没有已归档会话' : '暂无会话，点击「＋ 新对话」开始'}</li>`;
            return;
        }
        els.list.innerHTML = convs.map(c => {
            const active = (c.id === currentConvId);
            const archived = c.is_archived;
            return `<li class="conv-item ${active ? 'active' : ''} ${archived ? 'archived' : ''}" data-id="${c.id}">
                <div class="conv-item-title">${escapeHtml(c.title || '(未命名)')}${archived ? ' <span class="conv-tag">归档</span>' : ''}</div>
                <div class="conv-item-meta">
                    <span>${c.message_count || 0} 条</span>
                    <span>${fmtTimeShort(c.last_message_at)}</span>
                    ${c.has_summary ? '<span title="已摘要">∑</span>' : ''}
                </div>
                <div class="conv-item-actions">
                    <button type="button" class="conv-rename" title="改名">✎</button>
                    ${archived
                        ? '<button type="button" class="conv-unarchive" title="取消归档">↩</button>'
                        : '<button type="button" class="conv-archive" title="归档">📦</button>'}
                </div>
            </li>`;
        }).join('');
    }

    // ------------------------------------------------------------------
    // 切换会话：加载 messages
    // ------------------------------------------------------------------
    async function switchTo(convId) {
        if (!convId) return;
        try {
            const data = await fetchJSON(`/qa/api/conversations/${convId}/messages`);
            currentConvId = convId;
            try { localStorage.setItem('conversation_id', String(convId)); } catch (_) {}
            renderMessagesIntoThread(data.messages || []);
            highlightActive();
            // 通知 qa.js：当前 history 已被 DB 内容替换
            if (typeof window.setHistoryFromDB === 'function') {
                window.setHistoryFromDB(data.messages || []);
            }
        } catch (e) {
            if (e.message.includes('404')) {
                // 会话被删 → 清掉 + 新建
                try { localStorage.removeItem('conversation_id'); } catch (_) {}
                currentConvId = null;
                await ensureConv();
            } else {
                alert('加载会话失败：' + e.message);
            }
        }
    }

    function renderMessagesIntoThread(messages) {
        const thread = $('qa-thread');
        if (!thread) return;
        thread.innerHTML = '';
        if (messages.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'qa-empty';
            empty.innerHTML = '<p>👋 新会话开始。问点啥？</p>';
            thread.appendChild(empty);
            return;
        }
        messages.forEach(m => {
            if (typeof window.buildMessage === 'function') {
                thread.appendChild(window.buildMessage(m));
            }
        });
        thread.scrollTop = thread.scrollHeight;
        if (typeof window.renderMath === 'function') window.renderMath(thread);
    }

    function highlightActive() {
        els.list.querySelectorAll('.conv-item').forEach(li => {
            li.classList.toggle('active', Number(li.dataset.id) === currentConvId);
        });
    }

    // ------------------------------------------------------------------
    // 新建会话
    // ------------------------------------------------------------------
    async function newConversation(initialQuery) {
        try {
            const body = {};
            if (initialQuery) body.first_query = initialQuery;
            const resp = await fetchJSON('/qa/api/conversations', {
                method: 'POST',
                body: JSON.stringify(body),
            });
            // 防御：检查 ok + conversation 存在
            if (!resp.ok || !resp.data || !resp.data.conversation || !resp.data.conversation.id) {
                const msg = (resp.data && resp.data.message) || `HTTP ${resp.status || '?'}`;
                throw new Error('新建会话失败：' + msg);
            }
            currentConvId = resp.data.conversation.id;
            try { localStorage.setItem('conversation_id', String(currentConvId)); } catch (_) {}
            await loadList();
            // 清空 qa.js 的 in-memory history
            if (typeof window.setHistoryFromDB === 'function') window.setHistoryFromDB([]);
            const thread = $('qa-thread');
            if (thread) {
                thread.innerHTML = '<div class="qa-empty"><p>👋 新会话开始。问点啥？</p></div>';
            }
            return currentConvId;
        } catch (e) {
            alert('新建会话失败：' + e.message);
            return null;
        }
    }

    async function ensureConv() {
        if (currentConvId) return currentConvId;
        // 尝试从 localStorage 恢复
        try {
            const last = localStorage.getItem('conversation_id');
            if (last) {
                const data = await fetchJSON(`/qa/api/conversations/${last}/messages`).catch(() => null);
                if (data && data.conversation && !data.conversation.is_archived) {
                    currentConvId = last;
                    renderMessagesIntoThread(data.messages || []);
                    if (typeof window.setHistoryFromDB === 'function') window.setHistoryFromDB(data.messages || []);
                    return currentConvId;
                }
            }
        } catch (_) { /* 继续 */ }
        // 兜底：建一个
        return await newConversation();
    }

    // ------------------------------------------------------------------
    // 操作：改名 / 归档 / 取消归档
    // ------------------------------------------------------------------
    async function renameConv(convId, currentTitle) {
        const newTitle = prompt('新标题：', currentTitle || '');
        if (newTitle === null) return;
        try {
            await fetchJSON(`/qa/api/conversations/${convId}`, {
                method: 'PATCH',
                body: JSON.stringify({ title: newTitle }),
            });
            await loadList();
        } catch (e) {
            alert('改名失败：' + e.message);
        }
    }

    async function archiveConv(convId) {
        if (!confirm('归档后会在列表中隐藏（数据保留）。确定？')) return;
        try {
            await fetchJSON(`/qa/api/conversations/${convId}`, { method: 'DELETE' });
            if (currentConvId === convId) {
                currentConvId = null;
                try { localStorage.removeItem('conversation_id'); } catch (_) {}
                await ensureConv();
            }
            await loadList();
        } catch (e) {
            alert('归档失败：' + e.message);
        }
    }

    async function unarchiveConv(convId) {
        try {
            await fetchJSON(`/qa/api/conversations/${convId}`, {
                method: 'PATCH',
                body: JSON.stringify({ is_archived: false }),
            });
            await loadList();
        } catch (e) {
            alert('取消归档失败：' + e.message);
        }
    }

    // ------------------------------------------------------------------
    // 事件
    // ------------------------------------------------------------------
    els.list.addEventListener('click', (evt) => {
        const li = evt.target.closest('.conv-item');
        if (!li) return;
        const convId = Number(li.dataset.id);
        if (evt.target.classList.contains('conv-rename')) {
            renameConv(convId, li.querySelector('.conv-item-title').textContent);
            return;
        }
        if (evt.target.classList.contains('conv-archive')) {
            archiveConv(convId);
            return;
        }
        if (evt.target.classList.contains('conv-unarchive')) {
            unarchiveConv(convId);
            return;
        }
        switchTo(convId);
    });

    els.newBtn?.addEventListener('click', () => newConversation());
    els.archivedBtn?.addEventListener('click', () => {
        showArchived = !showArchived;
        els.archivedBtn.textContent = showArchived ? '📋 活跃会话' : '📦 已归档';
        loadList();
    });

    // ------------------------------------------------------------------
    // 提供给 qa.js / SSE 回调的接口
    // ------------------------------------------------------------------
    window.chat = {
        getCurrentConvId: () => currentConvId,
        setCurrentConvId: (id) => {
            currentConvId = id;
            if (id) {
                try { localStorage.setItem('conversation_id', String(id)); } catch (_) {}
            }
        },
        newConversation,
        switchTo,
        loadList,
    };

    // ------------------------------------------------------------------
    // 启动
    // ------------------------------------------------------------------
    (async () => {
        await loadList();
        await ensureConv();
    })();
})();
