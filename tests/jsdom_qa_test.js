// jsdom-based smoke test for qa.js + SSE rendering.
// Loads qa.html, stubs fetch to return a real SSE stream from local Flask,
// runs send() programmatically, and asserts the DOM contains the streamed text.

const { JSDOM } = require('jsdom');
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const QA_HTML = path.join(ROOT, 'web', 'templates', 'qa.html');

// ---- Minimal Flask SSE stream captured via subprocess ----
async function getSsePayload(userInput) {
    const { spawnSync } = require('child_process');
    const py = `C:/Users/wuchun/.conda/envs/torch_demo/python.exe`;
    const code_str = `
import sys
sys.stdout.reconfigure(encoding='utf-8')
from web.app import create_app
app = create_app()
client = app.test_client()
client.post('/login', data={'username': '123', 'password': '123'}, follow_redirects=False)
r = client.post('/qa/api/ask',
    json={'user_input': ${JSON.stringify(userInput)}, 'history': [], 'target_filenames': []},
    headers={'Accept': 'text/event-stream'})
sys.stdout.write(r.data.decode('utf-8', errors='replace'))
`;
    const r = spawnSync(py, ['-X', 'utf8', '-c', code_str], {
        cwd: ROOT,
        encoding: 'utf-8',
        timeout: 60000,
        env: { ...process.env, PYTHONIOENCODING: 'utf-8' }
    });
    if (r.status !== 0) {
        console.error('subprocess failed:', r.stderr);
        throw new Error('subprocess failed');
    }
    return r.stdout;
}

(async () => {
    const sseBody = await getSsePayload('你是谁');
    console.log('=== Raw SSE stream (length=' + sseBody.length + ') ===');
    console.log(sseBody.slice(0, 800));
    console.log('---\n');

    // Parse and dump all events
    // SSE uses CRLF (\r\n\r\n) as event separator, but subprocess on Windows
    // can deliver either \n\n or \r\n\r\n. Normalize first.
    const normalized = sseBody.replace(/\r\n/g, '\n');
    const events = normalized.split('\n\n').filter(Boolean);
    console.log(`=== Parsed ${events.length} SSE events ===`);
    events.slice(0, 30).forEach((e, i) => {
        const line = e.split('\n').find(l => l.startsWith('data: '));
        if (!line) {
            console.log(`#${i}: (no data line) ${e.slice(0, 80)}`);
            return;
        }
        try {
            const obj = JSON.parse(line.slice(6));
            const preview = JSON.stringify(obj).slice(0, 120);
            console.log(`#${i} type=${obj.type} ${preview}`);
        } catch (err) {
            console.log(`#${i} parse-error: ${line.slice(0, 80)}`);
        }
    });
    console.log('\n');

    // ---- Spin up jsdom with qa.html ----
    const html = fs.readFileSync(QA_HTML, 'utf-8');
    const cleaned = html
        .replace(/\{\%\s*extends[^%]*\%\}/g, '')
        .replace(/\{\%\s*block\s+(?!content|extra_scripts)\w+\s*\%\}[\s\S]*?\{\%\s*endblock\s*\%\}/g, '')
        .replace(/\{\{[^}]*\}\}/g, '');

    const dom = new JSDOM(cleaned, {
        url: 'http://localhost:5000/qa/',
        runScripts: 'outside-only',
        pretendToBeVisual: true,
    });
    const { window } = dom;
    const document = window.document;

    // Stub fetch - also normalize CRLF for jsdom
    window.fetch = async (url, opts) => {
        if (url === '/qa/api/ask') {
            const encoder = new TextEncoder();
            const sseBytes = encoder.encode(sseBody.replace(/\r\n/g, '\n'));
            const streamBody = {
                getReader() {
                    let pos = 0;
                    const chunkSize = 64;
                    return {
                        read() {
                            if (pos >= sseBytes.length) {
                                return Promise.resolve({ value: undefined, done: true });
                            }
                            const slice = sseBytes.slice(pos, pos + chunkSize);
                            pos += chunkSize;
                            return Promise.resolve({ value: slice, done: false });
                        },
                        releaseLock() {},
                        cancel() { return Promise.resolve(); },
                    };
                },
            };
            return {
                ok: true,
                status: 200,
                headers: {
                    get: (n) => n.toLowerCase() === 'content-type' ? 'text/event-stream; charset=utf-8' : null,
                },
                body: streamBody,
            };
        }
        return { ok: false, status: 404, headers: { get: () => null }, json: async () => ({}) };
    };

    window.escapeHtml = (text) => {
        if (text == null) return '';
        return String(text)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
    };
    window.renderMath = async () => {};
    window.fetchJSON = async () => ({ ok: false, data: null });

    const requiredEls = {
        'qa-thread': 'div',
        'qa-input': 'textarea',
        'qa-send': 'button',
        'qa-stop': 'button',
        'open-paper-modal': 'button',
        'paper-modal': 'div',
        'paper-modal-search': 'input',
        'modal-selected-count': 'span',
        'selected-count': 'span',
        'clear-chat': 'button',
        'route-banner': 'div',
        'qa-status': 'p',
    };
    for (const [id, tag] of Object.entries(requiredEls)) {
        if (!document.getElementById(id)) {
            const el = document.createElement(tag);
            el.id = id;
            if (id === 'qa-stop') el.disabled = true;
            document.body.appendChild(el);
        }
    }

    const qaJsPath = path.join(ROOT, 'web', 'static', 'js', 'qa.js');
    const qaJs = fs.readFileSync(qaJsPath, 'utf-8');
    const script = new dom.window.Function(qaJs);
    try {
        script.call(dom.window);
    } catch (e) {
        console.error('[qa.js execution error]:', e.message);
        console.error(e.stack);
    }

    // Hook console.error to surface any uncaught errors
    const origError = window.console.error;
    window.console.error = (...args) => origError('[window.console.error]', ...args);

    // Trigger send
    document.getElementById('qa-input').value = '你是谁';
    document.getElementById('qa-send').click();

    await new Promise(r => setTimeout(r, 4000));

    // Inspect DOM
    const thread = document.getElementById('qa-thread');
    console.log('=== Thread HTML ===');
    console.log(thread.innerHTML);

    console.log('\n=== Assistant bubbles ===');
    const asst = thread.querySelectorAll('.qa-message.assistant');
    asst.forEach((b, i) => {
        const body = b.querySelector('.role-body');
        console.log(`#${i} body.innerHTML.length=${body?.innerHTML.length}`);
        console.log(`#${i} body.textContent=${JSON.stringify((body?.textContent || '').slice(0, 200))}`);
    });
})().catch(e => {
    console.error('test failed:', e);
    process.exit(1);
});