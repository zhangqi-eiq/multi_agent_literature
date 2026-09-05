/* ============================================================
   admin_users.js — 用户管理（M1.d，仅管理员）

   - 拉 GET /admin/api/users 渲染表格
   - 每行 [重置密码] / [启用|停用] / [改 role]
   - 重置密码：POST → 显示 token + link（一次性）
   ============================================================ */
(function () {
    const $ = (id) => document.getElementById(id);
    const tbody = $('users-tbody');
    const errEl = $('users-error');
    const resetCard = $('reset-token-card');
    const resetJson = $('reset-token-json');

    function showError(msg) {
        if (!errEl) return;
        errEl.textContent = '⚠ ' + msg;
        errEl.style.display = 'inline-block';
    }
    function clearError() {
        if (!errEl) return;
        errEl.style.display = 'none';
    }

    function escape(s) {
        return (s == null ? '' : String(s))
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;');
    }

    function fmtDate(iso) {
        if (!iso) return '—';
        try {
            const d = new Date(iso);
            return d.toLocaleString();
        } catch (e) { return iso; }
    }

    async function fetchJSON(url, opts = {}) {
        const r = await fetch(url, Object.assign({
            headers: { 'Content-Type': 'application/json' },
            credentials: 'same-origin',
        }, opts));
        const data = await r.json().catch(() => ({ ok: false, message: '非 JSON 响应' }));
        if (!r.ok || data.ok === false) {
            throw new Error(data.message || ('HTTP ' + r.status));
        }
        return data;
    }

    async function loadUsers() {
        clearError();
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#999;">加载中...</td></tr>';
        try {
            const data = await fetchJSON('/admin/api/users');
            const users = data.users || [];
            if (users.length === 0) {
                tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#999;">暂无用户</td></tr>';
                return;
            }
            const meId = window.__ME_ID__ || null;  // 可选
            tbody.innerHTML = users.map(u => {
                const isMe = meId && u.id === meId;
                const status = u.is_active ? '<span class="status-pill status-ok">启用</span>' : '<span class="status-pill status-warn">停用</span>';
                return `<tr data-id="${u.id}" data-username="${escape(u.username)}" data-active="${u.is_active}" data-role="${escape(u.role)}">
                    <td>${u.id}</td>
                    <td>${escape(u.username)}${isMe ? ' <em style="color:#888;">(我)</em>' : ''}</td>
                    <td><select class="role-select" ${isMe ? 'disabled' : ''}>
                        <option value="user" ${u.role === 'user' ? 'selected' : ''}>user</option>
                        <option value="admin" ${u.role === 'admin' ? 'selected' : ''}>admin</option>
                    </select></td>
                    <td>${status}</td>
                    <td>${fmtDate(u.last_login_at)}</td>
                    <td>${fmtDate(u.created_at)}</td>
                    <td>
                        <button type="button" class="btn btn-ghost btn-sm reset-btn">🔑 重置密码</button>
                        <button type="button" class="btn btn-ghost btn-sm toggle-btn" ${isMe ? 'disabled' : ''}>
                            ${u.is_active ? '⛔ 停用' : '✅ 启用'}
                        </button>
                        <button type="button" class="btn btn-primary btn-sm save-role-btn" ${isMe ? 'disabled' : ''}>💾 保存 role</button>
                    </td>
                </tr>`;
            }).join('');
        } catch (e) {
            showError(e.message);
            tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#c00;">加载失败</td></tr>';
        }
    }

    async function handleReset(uid, username) {
        if (!confirm(`确定要为用户 ${username} 生成密码重置 token 吗？\n（旧的未使用 token 不会被取消）`)) return;
        try {
            const data = await fetchJSON(`/admin/api/users/${uid}/reset`, { method: 'POST', body: '{}' });
            resetCard.style.display = '';
            resetJson.textContent = JSON.stringify(data, null, 2);
            resetCard.scrollIntoView({ behavior: 'smooth' });
        } catch (e) {
            alert('生成 token 失败：' + e.message);
        }
    }

    async function handleToggle(uid, currentActive) {
        try {
            const data = await fetchJSON(`/admin/api/users/${uid}/toggle-active`, { method: 'POST', body: '{}' });
            alert(`已${data.user.is_active ? '启用' : '停用'}用户 ${data.user.username}`);
            loadUsers();
        } catch (e) {
            alert('操作失败：' + e.message);
        }
    }

    async function handleSaveRole(uid, newRole) {
        try {
            const data = await fetchJSON(`/admin/api/users/${uid}/role`, {
                method: 'PATCH',
                body: JSON.stringify({ role: newRole }),
            });
            alert(`已将 ${data.user.username} 的 role 改为 ${data.user.role}`);
            loadUsers();
        } catch (e) {
            alert('保存失败：' + e.message);
        }
    }

    // 事件代理
    tbody.addEventListener('click', (evt) => {
        const tr = evt.target.closest('tr[data-id]');
        if (!tr) return;
        const uid = Number(tr.dataset.id);
        const username = tr.dataset.username;
        if (evt.target.classList.contains('reset-btn')) {
            handleReset(uid, username);
        } else if (evt.target.classList.contains('toggle-btn')) {
            handleToggle(uid, tr.dataset.active === 'true');
        } else if (evt.target.classList.contains('save-role-btn')) {
            const sel = tr.querySelector('.role-select');
            handleSaveRole(uid, sel.value);
        }
    });

    $('refresh-users')?.addEventListener('click', loadUsers);
    $('close-reset-card')?.addEventListener('click', () => { resetCard.style.display = 'none'; });
    $('copy-reset-link')?.addEventListener('click', () => {
        try {
            const obj = JSON.parse(resetJson.textContent);
            const link = location.origin + obj.link;
            navigator.clipboard.writeText(link).then(
                () => alert('已复制链接到剪贴板：\n' + link),
                () => prompt('复制此链接：', link)
            );
        } catch (e) {
            alert('复制失败，请手动复制');
        }
    });

    loadUsers();
})();
