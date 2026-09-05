/* ============================================================
   Literature management page logic.

   Responsibilities:
   - Search-as-you-type over the cached paper list.
   - Pagination (10 items per page, matching the Streamlit default).
   - Top-bar actions: scan / rescan-all / parse / pull / refresh.
   - Per-row actions: view detail / open PDF / parse / pull / rescan.

   All endpoints live under /papers/api/* (see routes/papers.py).
   ============================================================ */

(function () {
    const state = {
        papers: [],
        page: 1,
        perPage: 10,
        query: '',
        // M3 P0-5：按 action 维度独立 busy。
        // - "scan" / "rescan-all" / "parse-pdf" / "parse" / "pull" / "refresh" / "upload" / "key-data"
        // - 全局互斥的：'refresh' 仍然走 false；其他可独立并发
        // - 顶层 action="scan-all-parsed" 同样支持
        busy: new Set(),
    };

    // helper：判断某 action 是否忙
    function isBusy(action) {
        if (state.busy.has(action)) return true;
        // 上传期间，所有 parse/scan/pull 都屏蔽（共享 IO）
        if (action && action !== 'upload' && state.busy.has('upload')) return true;
        return false;
    }

    // helper：标记 busy 并刷新按钮 UI
    function setBusy(action, on) {
        if (on) state.busy.add(action);
        else state.busy.delete(action);
        refreshActionButtons();
    }

    // 刷新顶部按钮 + 行内按钮的 disabled + is-loading
    function refreshActionButtons() {
        document.querySelectorAll('#papers-actions [data-action]').forEach(btn => {
            const a = btn.dataset.action;
            const b = isBusy(a);
            btn.disabled = b;
            btn.classList.toggle('is-loading', b);
        });
        // 行内按钮（解析/拉取等）也加 disabled
        document.querySelectorAll('.paper-detail-inline [data-detail]').forEach(btn => {
            const d = btn.dataset.detail;
            // pull 走全局 'pull' 忙闲；parse 走 'parse'
            let busy = false;
            if (d === 'parse') busy = isBusy('parse');
            else if (d === 'pull') busy = isBusy('pull');
            else if (d === 'rescan') busy = isBusy('scan');
            btn.disabled = busy;
            btn.classList.toggle('is-loading', busy);
        });
    }

    const els = {
        list: document.getElementById('paper-list'),
        count: document.getElementById('papers-count'),
        pagination: document.getElementById('pagination'),
        pageSelect: document.getElementById('page-select'),
        search: document.getElementById('papers-search'),
        progress: document.getElementById('papers-progress'),
        progressBar: document.getElementById('papers-progress-bar'),
        progressText: document.getElementById('papers-progress-text'),
        empty: document.getElementById('empty-state'),
        actions: document.getElementById('papers-actions'),
        uploadInput: document.getElementById('papers-upload-input'),
        uploadResult: document.getElementById('upload-result'),
        layerStatus: document.getElementById('layer-status'),
        layerStatusPill: document.getElementById('layer-status-pill'),
        layerStatusDetail: document.getElementById('layer-status-detail'),
        parserBackendSelect: document.getElementById('parser-backend-select'),
        keyDataBtn: document.getElementById('key-data-btn'),
    };

    if (!els.list) return; // not on this page

    document.querySelectorAll('#papers-actions [data-action]').forEach(btn => {
        btn.addEventListener('click', () => handleTopAction(btn.dataset.action));
    });

    document.querySelectorAll('#pagination [data-page]').forEach(btn => {
        btn.addEventListener('click', () => {
            const action = btn.dataset.page;
            if (action === 'prev' && state.page > 1) state.page--;
            if (action === 'next') state.page++;
            renderList();
        });
    });

    if (els.search) {
        els.search.addEventListener('input', () => {
            state.query = els.search.value.trim();
            state.page = 1;
            applyFilter();
            renderList();
        });
    }

    if (els.uploadInput) {
        els.uploadInput.addEventListener('change', evt => {
            const files = Array.from(evt.target.files || []);
            if (files.length) handleUpload(files);
            // 重置以便选同一文件再次上传
            evt.target.value = '';
        });
    }

    // Initial load ---------------------------------------------------------
    refreshPapers().then(() => renderList());
    refreshLayerStatus();

    // ----------------------------------------------------------------------
    async function refreshLayerStatus() {
        const res = await window.fetchJSON('/papers/api/layer-status');
        if (res.ok && res.data && res.data.ok) {
            renderLayerStatus(res.data.status);
        }
    }

    function renderLayerStatus(s) {
        if (!s) return;
        const detail = `L1 PDF ${s.layer1_pdfs} / 解析 ${s.layer1_parsed_dirs} | L2 详解 ${s.layer2_detail_mds} | L3 KB ${s.layer3_kb_entries}`;
        if (els.layerStatusDetail) els.layerStatusDetail.textContent = detail;

        // L1 解析率
        const parsedRatio = s.layer1_pdfs > 0 ? s.layer1_parsed_dirs / s.layer1_pdfs : 0;
        let cls = 'status-neutral', text = '⚠ 未解析 PDF';
        if (parsedRatio >= 0.9) { cls = 'status-ok'; text = '✓ 三层就绪'; }
        else if (parsedRatio > 0) { cls = 'status-warn'; text = '⚠ 部分 PDF 未解析'; }
        if (els.layerStatusPill) {
            els.layerStatusPill.className = `status-pill ${cls}`;
            els.layerStatusPill.textContent = text;
        }

        // 后端选择器：用服务端的 effective backend 作默认值
        if (els.parserBackendSelect) {
            const cur = els.parserBackendSelect.value;
            // 仅在尚未被用户改过时同步
            if (cur === 'auto' && s.parser_backend_effective) {
                // 已经在「auto」上，可不动（auto 已能正确路由）
            }
            // 展示 mineru key 状态
            const titleParts = [
                `配置后端：${s.parser_backend}`,
                `实际生效：${s.parser_backend_effective}`,
                `MinerU Key：${s.mineru_key_present ? '✓ 已配置' : '✗ 未配置'}`,
                `MinerU 语言：${s.mineru_language}`,
            ];
            els.parserBackendSelect.title = titleParts.join('\n');
        }
    }

    // ----------------------------------------------------------------------
    async function refreshPapers() {
        const res = await window.fetchJSON('/papers/api/list');
        if (res.ok && res.data && res.data.ok) {
            state.papers = res.data.papers || [];
        } else {
            state.papers = [];
        }
    }

    function applyFilter() {
        const q = state.query.toLowerCase();
        if (!q) {
            state.filtered = state.papers.slice();
        } else {
            state.filtered = state.papers.filter(p => {
                return (
                    (p.title || '').toLowerCase().includes(q) ||
                    (p.authors || []).join(' ').toLowerCase().includes(q) ||
                    (p.subfields || []).join(' ').toLowerCase().includes(q)
                );
            });
        }
    }

    function renderList() {
        applyFilter();
        const total = state.filtered.length;
        const totalPages = Math.max(1, Math.ceil(total / state.perPage));
        if (state.page > totalPages) state.page = totalPages;
        const start = (state.page - 1) * state.perPage;
        const slice = state.filtered.slice(start, start + state.perPage);

        els.count.textContent = total;
        els.list.innerHTML = '';

        if (total === 0) {
            els.empty.style.display = 'block';
            els.list.style.display = 'none';
            els.pagination.style.display = 'none';
            return;
        }

        els.empty.style.display = 'none';
        els.list.style.display = 'flex';
        els.pagination.style.display = total > state.perPage ? 'flex' : 'none';

        slice.forEach(paper => els.list.appendChild(buildCard(paper)));

        // Build page selector ----------------------------------------------
        els.pageSelect.innerHTML = '';
        for (let i = 1; i <= totalPages; i++) {
            const opt = document.createElement('option');
            opt.value = i;
            opt.textContent = `第 ${i} / ${totalPages} 页`;
            if (i === state.page) opt.selected = true;
            els.pageSelect.appendChild(opt);
        }
        els.pageSelect.onchange = () => {
            state.page = Number(els.pageSelect.value || 1);
            renderList();
        };
    }

    function buildCard(paper) {
        const wrapper = document.createElement('article');
        wrapper.className = 'paper-card';
        wrapper.dataset.filename = paper.filename;
        wrapper.innerHTML = `
            <div>
                <div class="paper-title">${window.escapeHtml((paper.title || paper.filename).slice(0, 60))}</div>
                <div class="paper-caption">
                    👤 ${window.escapeHtml((paper.authors || ['未知']).join(', '))} ·
                    📂 ${window.escapeHtml((paper.subfields || ['未分类']).join(', '))}
                </div>
            </div>
            <div>
                <span class="badge ${paper.has_md ? 'badge-success' : 'badge-warning'}">
                    ${paper.has_md ? '✓ 有详解' : '无详解'}
                </span>
            </div>
            <div>
                <span class="badge ${paper.is_open_source ? 'badge-info' : 'badge-neutral'}">
                    ${paper.is_open_source ? '开源' : '闭源'}
                </span>
            </div>
            <div></div>
            <div class="paper-actions">
                <button class="btn btn-secondary btn-sm" data-action="view">查看</button>
            </div>
        `;
        wrapper.querySelector('[data-action="view"]').addEventListener('click', () => {
            openDetail(paper.filename);
        });
        wrapper.addEventListener('click', evt => {
            if (evt.target.closest('.paper-actions')) return;
            openDetail(paper.filename);
        });
        return wrapper;
    }

    // ----------------------------------------------------------------------
    async function openDetail(filename) {
        const res = await window.fetchJSON(`/papers/api/detail/${encodeURIComponent(filename)}`);
        if (!res.ok || !res.data || !res.data.ok) {
            window.showToast('加载详情失败', 'error');
            return;
        }
        showDetailPanel(filename, res.data.paper);
    }

    function showDetailPanel(filename, paper) {
        // Close any existing panel
        document.querySelectorAll('.paper-detail-inline').forEach(el => el.remove());

        const card = document.querySelector(`.paper-card[data-filename="${cssEscape(filename)}"]`);
        if (!card) return;
        card.classList.add('expanded');

        // Phase 5：admin-only 行内按钮条件渲染（前端兜底）
        const isAdmin = !!window.IS_ADMIN;
        const adminRowButtons = isAdmin ? `
                <button class="btn btn-secondary btn-sm" data-detail="parse">📝 生成详解</button>
                <button class="btn btn-secondary btn-sm" data-detail="ingest" title="全量入库（含 Qdrant+KG）">⚡ 全量入库</button>
                <button class="btn btn-secondary btn-sm" data-detail="pull">📥 拉取代码</button>
                <button class="btn btn-secondary btn-sm" data-detail="rescan">🔄 重新扫描</button>
        ` : '';

        const panel = document.createElement('section');
        panel.className = 'paper-detail paper-detail-inline';
        panel.innerHTML = `
            <h4>${window.escapeHtml(paper.title)}</h4>
            <dl>
                <dt>作者</dt><dd>${window.escapeHtml((paper.authors || []).join(', ') || '未知')}</dd>
                <dt>摘要</dt><dd>${window.escapeHtml((paper.abstract || '无').slice(0, 500))}${(paper.abstract || '').length > 500 ? '...' : ''}</dd>
                <dt>关键词</dt><dd>${window.escapeHtml((paper.keywords || []).join(', ') || '—')}</dd>
                <dt>细分领域</dt><dd>${window.escapeHtml((paper.subfields || []).join(', ') || '—')}</dd>
                <dt>开源</dt><dd>${paper.is_open_source ? '是' : '否'}${paper.github_url ? ' · ' + window.escapeHtml(paper.github_url) : ''}</dd>
                <dt>方法概述</dt><dd>${window.escapeHtml((paper.method_summary || '—').slice(0, 400))}</dd>
                <dt>性能指标</dt><dd>${window.escapeHtml((paper.performance_summary || '—').slice(0, 200))}</dd>
                <dt>Qdrant 集合</dt><dd><code>${window.escapeHtml(paper.qdrant_collection || '—')}</code></dd>
            </dl>
            <div class="detail-actions">
                <button class="btn btn-secondary btn-sm" data-detail="pdf">📖 阅读PDF</button>
                <button class="btn btn-secondary btn-sm" data-detail="md">📄 查看详解</button>
                ${adminRowButtons}
                <button class="btn btn-ghost btn-sm" data-detail="close">收起</button>
            </div>
            <div class="md-content" data-md-container style="display:none;"></div>
            <div class="pdf-preview" data-pdf-container style="display:none;"></div>
        `;
        card.parentNode.insertBefore(panel, card.nextSibling);

        panel.querySelector('[data-detail="close"]').addEventListener('click', () => {
            panel.remove();
            card.classList.remove('expanded');
        });
        panel.querySelector('[data-detail="pdf"]').addEventListener('click', () => {
            openPdf(filename, panel);
        });
        panel.querySelector('[data-detail="md"]').addEventListener('click', () => {
            showMd(paper, panel);
        });
        const parseBtn = panel.querySelector('[data-detail="parse"]');
        if (parseBtn) parseBtn.addEventListener('click', () => generateDetail(filename, panel));
        const ingestBtn = panel.querySelector('[data-detail="ingest"]');
        if (ingestBtn) ingestBtn.addEventListener('click', () => ingestFull(filename, panel));
        const pullBtn = panel.querySelector('[data-detail="pull"]');
        if (pullBtn) pullBtn.addEventListener('click', () => pullCode(paper, filename));
        const rescanBtn = panel.querySelector('[data-detail="rescan"]');
        if (rescanBtn) rescanBtn.addEventListener('click', () => rescanPaper(filename));
    }

    function openPdf(filename, panel) {
        const container = panel.querySelector('[data-pdf-container]');
        // M3 P1-8：PDF.js 渲染（如果可用）；否则 iframe 兜底
        if (window.pdfjsLib) {
            renderPdfWithPdfJs(filename, container);
        } else {
            container.innerHTML = `<iframe src="/papers/api/pdf/${encodeURIComponent(filename)}"></iframe>`;
            container.style.display = 'block';
            container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }

    // M3 P1-8：用 PDF.js 渲染 PDF 到 canvas；带翻页 + 缩放
    async function renderPdfWithPdfJs(filename, container) {
        try {
            // PDF.js worker：CDN 直接用 .mjs worker
            const pdfjs = window.pdfjsLib;
            pdfjs.GlobalWorkerOptions.workerSrc = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@3.11.174/build/pdf.worker.min.mjs';
            const url = `/papers/api/pdf/${encodeURIComponent(filename)}`;
            // M3.x：增加搜索框（text 提取 + 高亮当前匹配）
            container.innerHTML = `
                <div class="pdfjs-toolbar">
                    <button type="button" class="btn btn-secondary btn-sm" data-pdfjs="prev">‹ 上一页</button>
                    <span class="pdfjs-page-info">第 <span data-pdfjs="cur">1</span> / <span data-pdfjs="total">?</span> 页</span>
                    <button type="button" class="btn btn-secondary btn-sm" data-pdfjs="next">下一页 ›</button>
                    <button type="button" class="btn btn-ghost btn-sm" data-pdfjs="zoom-out">−</button>
                    <span class="pdfjs-zoom-info"><span data-pdfjs="zoom">100</span>%</span>
                    <button type="button" class="btn btn-ghost btn-sm" data-pdfjs="zoom-in">+</button>
                    <input type="search" class="pdfjs-search" data-pdfjs="q" placeholder="🔍 搜索本页文本（Enter 跳下一个匹配）" />
                    <span class="pdfjs-search-info" data-pdfjs="search-info"></span>
                </div>
                <div class="pdfjs-canvas-wrap"><canvas></canvas></div>
                <div class="pdfjs-text-overlay" data-pdfjs="overlay" hidden></div>
            `;
            container.style.display = 'block';
            container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

            const task = pdfjs.getDocument(url);
            const pdf = await task.promise;
            const state = { pdf, page: 1, scale: 1.0, matches: [], matchIdx: -1 };

            const updateInfo = () => {
                container.querySelector('[data-pdfjs="cur"]').textContent = state.page;
                container.querySelector('[data-pdfjs="total"]').textContent = pdf.numPages;
                container.querySelector('[data-pdfjs="zoom"]').textContent = Math.round(state.scale * 100);
            };
            // 渲染当前页 + 抓 textContent 用于搜索
            const render = async () => {
                const p = await pdf.getPage(state.page);
                const viewport = p.getViewport({ scale: state.scale * 1.2 });
                const canvas = container.querySelector('canvas');
                canvas.width = viewport.width;
                canvas.height = viewport.height;
                const ctx = canvas.getContext('2d');
                const task = p.render({ canvasContext: ctx, viewport });
                await task.promise;
                // 提取文本（流式提取 → 拼成一个字符串 + 每段位置）
                const textTask = p.streamTextContent();
                let fullText = '';
                let item;
                while ((item = await textTask.items()) !== null) {
                    fullText += (item.str || '') + ' ';
                }
                state.pageText = fullText;
                state.matches = [];
                state.matchIdx = -1;
                updateInfo();
                updateSearchInfo();
            };
            // M3.x：搜索（大小写不敏感 + Enter 跳下一个匹配）
            const updateSearchInfo = () => {
                const info = container.querySelector('[data-pdfjs="search-info"]');
                if (!info) return;
                if (state.matches.length === 0) {
                    info.textContent = '';
                } else {
                    info.textContent = `${state.matchIdx + 1}/${state.matches.length}`;
                }
            };
            const runSearch = () => {
                const q = (container.querySelector('[data-pdfjs="q"]').value || '').trim();
                if (!q) {
                    state.matches = [];
                    state.matchIdx = -1;
                    updateSearchInfo();
                    return;
                }
                const re = new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
                state.matches = [];
                let m;
                while ((m = re.exec(state.pageText)) !== null) {
                    state.matches.push(m.index);
                    if (m.index === re.lastIndex) re.lastIndex++;  // 防 0 宽匹配死循环
                }
                state.matchIdx = state.matches.length > 0 ? 0 : -1;
                updateSearchInfo();
                highlightCurrentMatch();
            };
            const highlightCurrentMatch = () => {
                const overlay = container.querySelector('[data-pdfjs="overlay"]');
                if (!overlay) return;
                overlay.innerHTML = '';
                if (state.matchIdx < 0) {
                    overlay.hidden = true;
                    return;
                }
                const idx = state.matches[state.matchIdx];
                const q = container.querySelector('[data-pdfjs="q"]').value;
                overlay.textContent = `找到 "${q}" @ 字符 ${idx}（本页面匹配 ${state.matches.length} 处）`;
                overlay.hidden = false;
            };
            container.querySelector('[data-pdfjs="prev"]').onclick = () => {
                if (state.page > 1) { state.page--; render(); }
            };
            container.querySelector('[data-pdfjs="next"]').onclick = () => {
                if (state.page < pdf.numPages) { state.page++; render(); }
            };
            container.querySelector('[data-pdfjs="zoom-in"]').onclick = () => {
                state.scale = Math.min(state.scale + 0.25, 3.0); render();
            };
            container.querySelector('[data-pdfjs="zoom-out"]').onclick = () => {
                state.scale = Math.max(state.scale - 0.25, 0.5); render();
            };
            const qInput = container.querySelector('[data-pdfjs="q"]');
            qInput.addEventListener('input', runSearch);
            qInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter') {
                    e.preventDefault();
                    if (state.matches.length === 0) {
                        runSearch();
                    } else {
                        state.matchIdx = (state.matchIdx + 1) % state.matches.length;
                        updateSearchInfo();
                        highlightCurrentMatch();
                    }
                }
            });
            await render();
        } catch (e) {
            // 兜底：iframe
            console.warn('[papers] PDF.js 渲染失败，回退 iframe：', e);
            container.innerHTML = `<iframe src="/papers/api/pdf/${encodeURIComponent(filename)}"></iframe>`;
        }
    }

    function showMd(paper, panel) {
        const container = panel.querySelector('[data-md-container]');
        const content = paper.md_content || '_暂无 MD 详解。_';
        container.innerHTML = renderMarkdown(content);
        container.style.display = 'block';
        container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        window.renderMath(container);
    }

    async function generateDetail(filename, panel) {
        if (isBusy('parse')) return;
        setBusy('parse', true);
        window.showToast('正在生成详解...', 'info');
        // M3 P0-3：真调 /papers/api/parse（per-paper）
        const res = await window.fetchJSON('/papers/api/parse', {
            method: 'POST',
            body: { filename },
        });
        if (res.ok && res.data && res.data.ok && res.data.job_id) {
            const final = await pollJob(res.data.job_id, (job) => {
                if (job.message) els.progressText.textContent = job.message;
            });
            window.showToast(final && final.status === 'done' ? '✓ 详解生成成功' : '⚠ 任务未完成', final && final.status === 'done' ? 'success' : 'warning');
        } else {
            window.showToast((res.data && res.data.message) || '生成失败', 'error');
        }
        setBusy('parse', false);
        await refreshPapers();
        renderList();
    }

    async function ingestFull(filename, panel) {
        if (isBusy('ingest')) return;
        setBusy('ingest', true);
        window.showToast(`⚡ 全量入库 ${filename}（20-40 分钟）...`, 'info', 4000);
        const res = await window.fetchJSON('/papers/api/ingest', {
            method: 'POST',
            body: { filename },
        });
        if (res.ok && res.data && res.data.ok && res.data.job_id) {
            const final = await pollJob(res.data.job_id, (job) => {
                if (job.message) els.progressText.textContent = job.message;
                if (job.progress != null) els.progressBar.style.width = job.progress + '%';
            });
            els.progress.style.display = 'none';
            window.showToast(final && final.status === 'done' ? '✓ 入库完成' : '⚠ 入库未完成', final && final.status === 'done' ? 'success' : 'warning');
        } else {
            window.showToast((res.data && res.data.message) || '入库启动失败', 'error');
        }
        setBusy('ingest', false);
        await refreshPapers();
        renderList();
    }

    async function pullCode(paper, filename) {
        if (!paper.github_url) {
            window.showToast('该文献没有开源链接', 'warning');
            return;
        }
        if (isBusy('pull')) return;
        setBusy('pull', true);
        window.showToast('正在拉取代码...', 'info');
        const res = await window.fetchJSON('/papers/api/pull', {
            method: 'POST',
            body: { github_url: paper.github_url, filename },
        });
        if (res.ok && res.data && res.data.ok) {
            window.showToast(res.data.message || '代码已拉取', 'success');
            // M3 P0-4：拉取代码成功后立刻刷新 paper 列表（has_md/code_path 字段）
            await refreshPapers();
            renderList();
        } else {
            window.showToast((res.data && res.data.message) || '拉取失败', 'error');
        }
        setBusy('pull', false);
    }

    async function rescanPaper(filename) {
        if (isBusy('scan')) return;
        setBusy('scan', true);
        window.showToast('正在重新扫描...', 'info');
        const res = await window.fetchJSON('/papers/api/rescan', {
            method: 'POST',
            body: { filename },
        });
        if (res.ok && res.data && res.data.ok) {
            window.showToast('✓ 重新扫描成功', 'success');
            await refreshPapers();
            renderList();
            await refreshLayerStatus();
        } else {
            window.showToast('重新扫描失败', 'error');
        }
        setBusy('scan', false);
    }

    // ----------------------------------------------------------------------
    async function handleTopAction(action) {
        if (action === 'refresh') {
            await refreshPapers();
            renderList();
            window.showToast('已刷新', 'info');
            return;
        }

        if (isBusy(action)) {
            window.showToast('正在处理，请稍后再试', 'warning');
            return;
        }
        setBusy(action, true);

        try {
            if (action === 'scan') {
                await runWithProgress('正在增量扫描...', '/papers/api/scan', { rescan_all: false });
                await refreshLayerStatus();
            } else if (action === 'rescan-all') {
                await runWithProgress('正在重新扫描全部文献...', '/papers/api/scan', { rescan_all: true });
                await refreshLayerStatus();
            } else if (action === 'parse-pdf') {
                const backend = els.parserBackendSelect ? els.parserBackendSelect.value : 'auto';
                const hint = backend === 'mineru' ? '（MinerU 精准解析，需联网）'
                    : backend === 'local' ? '（本地 PyMuPDF）'
                    : '（自动选择）';
                await runWithProgress(
                    `正在解析 PDF → Markdown（第一层）${hint}...`,
                    '/papers/api/parse-pdf',
                    { backend },
                );
                await refreshLayerStatus();
            } else if (action === 'ingest') {
                // 全量入库所有 PDF（管理员手动触发）
                const targets = state.papers.filter(p => p.filename);
                if (!targets.length) {
                    window.showToast('暂无可入库的文献', 'warning');
                } else if (confirm(`⚡ 全量入库 ${targets.length} 篇 PDF？\n（包含 Qdrant 向量化 + KG 抽取，预计 20-40 分钟）`)) {
                    await runWithProgress(
                        `⚡ 全量入库 ${targets.length} 篇（后台执行，可能 20-40 分钟）...`,
                        '/papers/api/parse',
                        {},
                    );
                }
                await refreshLayerStatus();
            } else if (action === 'rebuild-kg') {
                // 全量 KG 重建（admin only）：入队 → 返回 position
                if (!confirm('🕸 全量重建知识图谱？\n（会清空 entity collection，重抽所有论文实体，预计 20-40 分钟）')) return;
                const res = await window.fetchJSON('/papers/api/rebuild-kg', { method: 'POST', body: {} });
                if (res.ok && res.data && res.data.ok) {
                    window.showToast(res.data.message || '已入队', 'success', 4000);
                } else {
                    window.showToast((res.data && res.data.message) || '入队失败', 'error');
                }
            } else if (action === 'key-data') {
                await openKeyDataForSelection();
            } else if (action === 'parse') {
                await runWithProgress('正在生成详解...', '/papers/api/parse', {});
            } else if (action === 'pull') {
                const targets = state.papers.filter(p => p.is_open_source);
                if (!targets.length) {
                    window.showToast('暂无可拉取的开源论文', 'warning');
                } else {
                    for (const p of targets) {
                        await pullCode({ github_url: p.github_url }, p.filename);
                    }
                }
            }
        } finally {
            setBusy(action, false);
            await refreshPapers();
            renderList();
        }
    }

    async function runWithProgress(label, url, body) {
        els.progress.style.display = 'block';
        els.progressText.textContent = label;
        // M3 P1-5：直接置 0 让 progress_cb 接管
        els.progressBar.style.width = '0%';
        const res = await window.fetchJSON(url, { method: 'POST', body });
        if (res.ok && res.data && res.data.ok && res.data.job_id) {
            // 异步任务 → 轮询 job（含 progress）
            const final = await pollJob(res.data.job_id, (job) => {
                if (job.progress != null) {
                    els.progressBar.style.width = Math.min(100, job.progress) + '%';
                }
                if (job.message) {
                    els.progressText.textContent = job.message;
                }
            });
            els.progressBar.style.width = '100%';
            await new Promise(r => setTimeout(r, 200));
            els.progress.style.display = 'none';
            els.progressBar.style.width = '0%';
            if (final && final.status === 'done') {
                const msg = (final.result && (final.result.message || final.result.ok)) ? (final.result.message || '完成') : '完成';
                window.showToast(msg, 'success');
            } else if (final && final.status === 'failed') {
                window.showToast(final.error || '任务失败', 'error');
            } else {
                window.showToast('完成', 'success');
            }
        } else {
            // 同步响应（含 fail）
            els.progressBar.style.width = '100%';
            await new Promise(r => setTimeout(r, 200));
            els.progress.style.display = 'none';
            els.progressBar.style.width = '0%';
            if (res.ok && res.data && res.data.ok) {
                window.showToast(res.data.message || '完成', 'success');
                // M3 P0-6：失败信息也展示
                if (res.data.errors && res.data.errors.length) {
                    showUploadResult({ saved: [], errors: res.data.errors });
                }
            } else {
                const errs = (res.data && res.data.errors) || [(res.data && res.data.message) || '请求失败'];
                window.showToast(errs.join('; '), 'error', 4800);
                showUploadResult({ saved: [], errors: errs });
            }
        }
    }

    async function pollJob(jobId, onTick) {
        // Phase 5：全量入库可能 20-40 分钟，原 5min 超时不够
        const start = Date.now();
        const timeout = 2400000; // 40 min
        while (Date.now() - start < timeout) {
            const res = await window.fetchJSON(`/papers/api/job/${encodeURIComponent(jobId)}`);
            if (res.ok && res.data && res.data.ok && res.data.job) {
                const job = res.data.job;
                if (onTick) onTick(job);
                if (job.status === 'done' || job.status === 'failed') return job;
            }
            await new Promise(r => setTimeout(r, 1000));
        }
        return null;
    }

    async function handleUpload(files) {
        if (isBusy('upload')) {
            window.showToast('正在处理，请稍后再上传', 'warning');
            return;
        }
        setBusy('upload', true);
        try {
            const fd = new FormData();
            files.forEach(f => fd.append('files', f));
            els.progress.style.display = 'block';
            els.progressText.textContent = `正在上传 ${files.length} 个文件...`;
            animateProgress(els.progressBar);
            const resp = await fetch('/papers/api/upload', { method: 'POST', body: fd });
            els.progressBar.style.width = '100%';
            await new Promise(r => setTimeout(r, 200));
            els.progress.style.display = 'none';
            els.progressBar.style.width = '0%';

            let data = null;
            try { data = await resp.json(); } catch (e) { data = null; }
            if (resp.ok && data && data.ok) {
                const errs = (data.errors || []);
                const msg = errs.length
                    ? `✓ 上传 ${data.saved.length} 个（${errs.length} 个失败）`
                    : (data.message || `✓ 上传 ${data.saved.length} 个文件`);
                window.showToast(msg, errs.length ? 'warning' : 'success', 4000);
                // M3 P0-6：失败也调 showUploadResult，让 errors 字段展示
                showUploadResult(data);
                await refreshPapers();
                renderList();
            } else {
                window.showToast((data && data.message) || '上传失败', 'error');
                showUploadResult({ saved: [], errors: [(data && data.message) || '上传失败'] });
            }
        } catch (e) {
            window.showToast('上传失败：' + (e.message || e), 'error');
            showUploadResult({ saved: [], errors: [e.message || String(e)] });
        } finally {
            setBusy('upload', false);
        }
    }

    function showUploadResult(data) {
        if (!els.uploadResult) return;
        const saved = data.saved || [];
        const errors = data.errors || [];
        const items = saved.map(s => `<li>✓ <code>${window.escapeHtml(s.filename)}</code> (${formatSize(s.size)})</li>`).join('');
        const errItems = errors.map(e => `<li class="err">⚠ ${window.escapeHtml(e)}</li>`).join('');
        els.uploadResult.innerHTML = `
            <h4>📤 上传结果</h4>
            <p>保存目录: <code>${window.escapeHtml(data.pdf_dir || '')}</code></p>
            ${items ? `<ul>${items}</ul>` : ''}
            ${errItems ? `<ul>${errItems}</ul>` : ''}
        `;
        els.uploadResult.style.display = 'block';
    }

    function formatSize(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function animateProgress(bar) {
        let pct = 5;
        bar.style.width = pct + '%';
        const id = setInterval(() => {
            pct = Math.min(pct + 7, 90);
            bar.style.width = pct + '%';
        }, 250);
        // 兜底自清理：4s 后无论是否还在动画都强制停掉
        setTimeout(() => clearInterval(id), 4000);
        return id;
    }

    // ----------------------------------------------------------------------
    // 关键数据（来自 MinerU content_list.json）
    // ----------------------------------------------------------------------
    async function openKeyDataForSelection() {
        // 让用户从文献列表里挑一篇（如果当前页面没有选中态则用第一篇）
        const papers = (state.papers || []).filter(p => p.filename);
        if (!papers.length) {
            window.showToast('当前文献列表为空', 'warning');
            return;
        }
        const choice = await pickPaperDialog(papers);
        if (!choice) return;
        const stem = choice.filename.replace(/\.pdf$/i, '');
        const res = await window.fetchJSON(
            `/papers/api/key-data?stem=${encodeURIComponent(stem)}`,
        );
        if (!res.ok || !res.data || !res.data.ok) {
            window.showToast((res.data && res.data.message) || '未找到关键数据', 'warning');
            return;
        }
        renderKeyData(choice, res.data.key_data);
    }

    function pickPaperDialog(papers) {
        return new Promise((resolve) => {
            const overlay = document.createElement('div');
            overlay.className = 'paper-modal';
            overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,0.4);display:flex;align-items:center;justify-content:center;z-index:9999;';
            overlay.innerHTML = `
                <div style="background:#fff;padding:20px 24px;border-radius:8px;min-width:380px;max-width:560px;max-height:80vh;display:flex;flex-direction:column;">
                    <h4 style="margin:0 0 12px;">🔑 选择要查看关键数据的文献</h4>
                    <select id="key-data-pick" size="8" style="flex:1;min-height:200px;font-size:13px;padding:6px;">
                        ${papers.map(p => `<option value="${window.escapeHtml(p.filename)}">${window.escapeHtml(p.title || p.filename)}</option>`).join('')}
                    </select>
                    <div style="margin-top:14px;display:flex;justify-content:flex-end;gap:8px;">
                        <button type="button" class="btn btn-ghost" data-key="cancel">取消</button>
                        <button type="button" class="btn btn-primary" data-key="ok">查看</button>
                    </div>
                </div>
            `;
            document.body.appendChild(overlay);
            const close = (result) => {
                document.body.removeChild(overlay);
                resolve(result);
            };
            overlay.addEventListener('click', (e) => {
                if (e.target === overlay) close(null);
                else if (e.target.dataset.key === 'cancel') close(null);
                else if (e.target.dataset.key === 'ok') {
                    const sel = overlay.querySelector('#key-data-pick');
                    const filename = sel.value;
                    const p = papers.find(x => x.filename === filename);
                    close(p || null);
                }
            });
        });
    }

    function renderKeyData(paper, kd) {
        // 复用 layer-status 区域下方插入面板（不抢弹窗）
        const root = els.layerStatus ? els.layerStatus.parentElement : document.body;
        const old = document.getElementById('key-data-panel');
        if (old) old.remove();

        const panel = document.createElement('div');
        panel.id = 'key-data-panel';
        panel.className = 'key-data-panel';

        const sections = [];
        sections.push(`<h4>🔑 关键数据 · <code>${window.escapeHtml(paper.title || paper.filename)}</code> <span class="key-data-pill">${window.escapeHtml(kd.content_list_path || '')}</span></h4>`);

        sections.push(`<div class="key-data-section">
            <h5>📌 标题</h5>
            <p>${kd.title ? window.escapeHtml(kd.title) : '<span class="key-data-empty">（未识别）</span>'}</p>
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>👥 作者 (${(kd.authors || []).length})</h5>
            ${(kd.authors || []).length
                ? `<ul class="key-data-list">${kd.authors.map(a => `<li>${window.escapeHtml(a)}</li>`).join('')}</ul>`
                : '<p class="key-data-empty">（未识别）</p>'}
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>📝 摘要</h5>
            <p>${kd.abstract ? window.escapeHtml(kd.abstract.slice(0, 600)) + (kd.abstract.length > 600 ? '…' : '') : '<span class="key-data-empty">（未识别）</span>'}</p>
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>📚 章节 (${(kd.sections || []).length})</h5>
            ${(kd.sections || []).length
                ? `<ul class="key-data-list">${kd.sections.slice(0, 30).map(s => `<li>p${s.page} · ${window.escapeHtml(s.title)}</li>`).join('')}</ul>`
                : '<p class="key-data-empty">（未识别）</p>'}
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>🖼 图片 (${(kd.figures || []).length})</h5>
            ${(kd.figures || []).length
                ? `<ul class="key-data-list">${kd.figures.slice(0, 20).map(f => {
                    const stem = (paper.filename || '').replace(/\.pdf$/i, '');
                    const imgUrl = f.img_path
                        ? `/papers/api/asset/${encodeURIComponent(stem)}/${encodeURI(f.img_path.replace(/^[\\/]+/, ''))}`
                        : null;
                    return `<li>
                        <div>p${f.page} · ${window.escapeHtml(f.caption || '(无标题)')}</div>
                        ${imgUrl ? `<img src="${imgUrl}" alt="${window.escapeHtml(f.caption || '')}" loading="lazy" style="max-width:240px;max-height:180px;border-radius:4px;margin-top:4px;border:1px solid #ddd;" />` : ''}
                    </li>`;
                }).join('')}</ul>`
                : '<p class="key-data-empty">（未识别）</p>'}
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>📊 表格 (${(kd.tables || []).length})</h5>
            ${(kd.tables || []).length
                ? `<ul class="key-data-list">${kd.tables.slice(0, 20).map(t => `<li>p${t.page} · ${window.escapeHtml(t.caption || '(无标题)')}</li>`).join('')}</ul>`
                : '<p class="key-data-empty">（未识别）</p>'}
        </div>`);

        sections.push(`<div class="key-data-section">
            <h5>📖 参考文献 (${(kd.references || []).length})</h5>
            ${(kd.references || []).length
                ? `<ul class="key-data-list">${kd.references.slice(0, 10).map(r => `<li>${window.escapeHtml(r)}</li>`).join('')}</ul>`
                : '<p class="key-data-empty">（未识别）</p>'}
        </div>`);

        sections.push(`<p class="key-data-empty">共 ${kd.total_blocks || 0} 个结构化块</p>`);
        const close = document.createElement('button');
        close.type = 'button';
        close.className = 'btn btn-ghost btn-sm';
        close.textContent = '✕ 关闭';
        close.style.cssText = 'margin-top:8px;';
        close.addEventListener('click', () => panel.remove());

        panel.innerHTML = sections.join('');
        panel.appendChild(close);
        root.appendChild(panel);
        panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // Tiny markdown -> HTML converter used for the detail MD preview.
    // M3 P1-6：升级到 markdown-it CDN（CDN 失败则降级到自实现）
    function renderMarkdown(src) {
        if (window.markdownit) {
            const md = window.markdownit({
                html: false,           // 防 XSS：不允许原始 HTML
                linkify: true,
                typographer: true,
                breaks: false,
            });
            // markdown-it 不自动处理 \(...\) / \[...\]；让 KaTeX auto-render 处理
            // 调用方随后会调 window.renderMath(el)
            return md.render(src || '');
        }
        return _fallbackMarkdown(src || '');
    }

    // markdown-it CDN 加载失败时的兜底（自实现）
    function _fallbackMarkdown(src) {
        const lines = src.split(/\n/);
        let html = '';
        let inCode = false;
        let buffer = [];
        const flushParagraph = () => {
            if (buffer.length) {
                html += '<p>' + _inlineFormat(buffer.join(' ')) + '</p>';
                buffer = [];
            }
        };
        for (const raw of lines) {
            const line = raw.trimEnd();
            if (line.startsWith('```')) {
                flushParagraph();
                if (!inCode) { html += '<pre><code>'; inCode = true; }
                else { html += '</code></pre>'; inCode = false; }
                continue;
            }
            if (inCode) { html += window.escapeHtml(line) + '\n'; continue; }
            if (!line.trim()) { flushParagraph(); continue; }
            if (line.startsWith('### ')) { flushParagraph(); html += `<h4>${_inlineFormat(line.slice(4))}</h4>`; continue; }
            if (line.startsWith('## '))  { flushParagraph(); html += `<h3>${_inlineFormat(line.slice(3))}</h3>`; continue; }
            if (line.startsWith('# '))   { flushParagraph(); html += `<h2>${_inlineFormat(line.slice(2))}</h2>`; continue; }
            if (/^\s*[-*]\s+/.test(line)) { flushParagraph(); html += `<ul><li>${_inlineFormat(line.replace(/^\s*[-*]\s+/, ''))}</li></ul>`; continue; }
            buffer.push(line);
        }
        flushParagraph();
        return html;
    }

    function _inlineFormat(line) {
        let out = window.escapeHtml(line);
        out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
        out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
        out = out.replace(/\*([^*]+)\*/g, '<em>$1</em>');
        out = out.replace(/\$([^$]+)\$/g, '\\($1\\)');
        out = out.replace(/\$\$([^$]+)\$\$/g, '\\[$1\\]');
        return out;
    }

    function cssEscape(s) {
        if (window.CSS && CSS.escape) return CSS.escape(s);
        return s.replace(/(["\\])/g, '\\$1');
    }
})();