/* ============================================================
   Settings page logic (Phase 6 重写).

   - Agent Core 表单 → POST /settings/api/agent（admin only）
   - 我的路径表单 → POST /settings/api/paths（任何登录用户）
   - 偏好画像 + 长期记忆（M1.c / M4）保留
   ============================================================ */

(function () {
    const $ = (id) => document.getElementById(id);

    // ============================================================
    // 1. Agent Core 表单（admin only）
    // ============================================================
    const agentForm = $('agent-config-form');
    const agentStatus = $('agent-config-status');
    if (agentForm) {
        agentForm.addEventListener('submit', async evt => {
            evt.preventDefault();
            if (agentStatus) agentStatus.textContent = '保存中...';

            const payload = _parseDottedForm(agentForm);
            // 校验 checkbox 未勾选时 form 不会包含该字段，需要补 false
            for (const name of ['features.hyde', 'features.bm25', 'features.graphrag']) {
                if (!(name in payload.features || {})) {
                    if (!payload.features) payload.features = {};
                    payload.features[name.split('.')[1]] = false;
                }
            }
            // 已经在 _parseDottedForm 里把 features.hyde 等收进了 payload.features
            // （如果 checkbox 未选则根本没提交，由后端默认 False 处理）

            const res = await window.fetchJSON('/settings/api/agent', {
                method: 'POST',
                body: payload,
            });

            if (res.ok && res.data && res.data.ok) {
                if (agentStatus) agentStatus.textContent = '✓ 已保存';
                window.showToast('✓ Agent Core 配置已保存', 'success');
                // 更新底部 JSON 预览
                const json = $('agent-config-json');
                if (json) json.textContent = JSON.stringify(res.data.agent_config, null, 2);
            } else {
                const errs = (res.data && res.data.errors) || ['保存失败'];
                if (agentStatus) agentStatus.textContent = '❌ ' + errs.join('; ');
                window.showToast(errs.join('; '), 'error', 4800);
            }
        });
    }

    // ============================================================
    // 2. 我的路径表单（任何登录用户）
    // ============================================================
    const myPathsForm = $('my-paths-form');
    const myPathsStatus = $('my-paths-status');
    if (myPathsForm) {
        myPathsForm.addEventListener('submit', async evt => {
            evt.preventDefault();
            if (myPathsStatus) myPathsStatus.textContent = '保存中...';
            const payload = {
                pdf_dir: myPathsForm.pdf_dir.value,
                parsed_dir: myPathsForm.parsed_dir.value,
                code_dir: myPathsForm.code_dir.value,
                detail_md_dir: myPathsForm.detail_md_dir.value,
            };
            const res = await window.fetchJSON('/settings/api/paths', {
                method: 'POST',
                body: payload,
            });
            if (res.ok && res.data && res.data.ok) {
                if (myPathsStatus) myPathsStatus.textContent = '✓ 已保存';
                window.showToast('✓ 路径已保存', 'success');
            } else {
                const errs = (res.data && res.data.errors) || ['保存失败'];
                if (myPathsStatus) myPathsStatus.textContent = '❌ ' + errs.join('; ');
                window.showToast(errs.join('; '), 'error', 4800);
            }
        });
    }

    // ============================================================
    // 3. dotted name 解析：llm.backend → {llm: {backend: '...'}}
    //    a.b.c → {a: {b: {c: ...}}}
    // ============================================================
    function _parseDottedForm(form) {
        const out = {};
        const elements = form.querySelectorAll('input[name], select[name], textarea[name]');
        for (const el of elements) {
            const name = el.name;
            if (!name) continue;
            // checkbox 未勾选 → 跳过
            if (el.type === 'checkbox' && !el.checked) continue;
            let value;
            if (el.type === 'checkbox') {
                value = el.value === '1' || el.value === 'true' || el.value === true;
            } else if (el.type === 'number') {
                value = el.value === '' ? null : Number(el.value);
            } else {
                value = el.value;
            }
            _setDeep(out, name.split('.'), value);
        }
        return out;
    }

    function _setDeep(obj, keys, value) {
        let cur = obj;
        for (let i = 0; i < keys.length - 1; i++) {
            const k = keys[i];
            if (!(k in cur) || typeof cur[k] !== 'object' || cur[k] === null) {
                cur[k] = {};
            }
            cur = cur[k];
        }
        cur[keys[keys.length - 1]] = value;
    }

    // ============================================================
    // 4. 研究偏好画像（M1.c）
    // ============================================================
    const profileCard = $('profile-card');
    if (profileCard) {
        const els = {
            focus: $('profile-research_focus'),
            keywords: $('profile-custom_keywords'),
            expertise: $('profile-expertise_level'),
            style: $('profile-answer_style'),
            save: $('profile-save'),
            status: $('profile-status'),
        };

        async function loadProfile() {
            try {
                const r = await fetch('/settings/api/profile', { credentials: 'same-origin' });
                const data = await r.json();
                if (!data.ok) throw new Error(data.message || '加载失败');
                const p = data.profile || {};
                if (els.focus) els.focus.value = p.research_focus || '';
                if (els.keywords) els.keywords.value = p.custom_keywords || '';
                if (els.expertise) els.expertise.value = p.expertise_level || 'researcher';
                if (els.style) els.style.value = p.answer_style || 'detailed';
            } catch (e) {
                if (els.status) els.status.textContent = '⚠ ' + e.message;
            }
        }

        els.save?.addEventListener('click', async () => {
            els.status.textContent = '保存中...';
            try {
                const r = await fetch('/settings/api/profile', {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    credentials: 'same-origin',
                    body: JSON.stringify({
                        research_focus: els.focus?.value || '',
                        custom_keywords: els.keywords?.value || '',
                        expertise_level: els.expertise?.value || 'researcher',
                        answer_style: els.style?.value || 'detailed',
                    }),
                });
                const data = await r.json();
                if (!r.ok || !data.ok) {
                    els.status.textContent = '❌ ' + (data.message || ('HTTP ' + r.status));
                    return;
                }
                els.status.textContent = '✓ 已保存（影响主控 system prompt 拼接）';
            } catch (e) {
                els.status.textContent = '❌ ' + e.message;
            }
        });

        loadProfile();
    }

    // ============================================================
    // 5. 长期记忆卡片（M4）
    // ============================================================
    const memList = $('memory-list');
    const memRefresh = $('memory-refresh');
    const memClear = $('memory-clear');
    const memStatus = $('memory-status');

    const KIND_LABEL = {
        paper: '📄 论文', topic: '🔍 主题', param: '⚙ 参数', preference: '💡 偏好',
    };
    const KIND_ICON = { paper: '📄', topic: '🔍', param: '⚙', preference: '💡' };

    async function loadMemory() {
        if (!memList) return;
        memStatus.textContent = '加载中...';
        const res = await window.fetchJSON('/settings/api/memory');
        if (!res.ok || !res.data || !res.data.ok) {
            memStatus.textContent = '❌ 加载失败';
            memList.innerHTML = '<p class="help-text">暂无长期记忆</p>';
            return;
        }
        const items = res.data.items || [];
        if (!items.length) {
            memList.innerHTML = '<p class="help-text">（暂无记录）聊几轮后这里会自动出现实体。</p>';
            memStatus.textContent = `共 0 条`;
            return;
        }
        memList.innerHTML = items.map(it => `
            <div class="memory-item" data-kind="${window.escapeHtml(it.kind)}">
                <span class="memory-kind-tag">${KIND_ICON[it.kind] || '·'} ${window.escapeHtml(KIND_LABEL[it.kind] || it.kind)}</span>
                <span class="memory-content">${window.escapeHtml(it.content)}</span>
                <span class="memory-weight">×${it.weight}</span>
            </div>
        `).join('');
        memStatus.textContent = `共 ${items.length} 条`;
    }

    if (memRefresh) memRefresh.addEventListener('click', loadMemory);
    if (memClear) memClear.addEventListener('click', async () => {
        if (!confirm('确定要清空所有长期记忆？')) return;
        const res = await window.fetchJSON('/settings/api/memory', { method: 'DELETE' });
        if (res.ok && res.data && res.data.ok) {
            window.showToast(`✓ 已清空 ${res.data.deleted} 条`, 'success');
            await loadMemory();
        } else {
            window.showToast('清空失败', 'error');
        }
    });
    if (memList) loadMemory();
})();