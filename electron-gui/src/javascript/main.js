const { app, BrowserWindow, net, ipcMain } = require('electron');
const path = require('path');
const { pathToFileURL } = require('url');
const http = require('node:http');

const API_PORT = 5000;
const REQUEST_TIMEOUT_MS = 300000;


let win = null;
let shutdownStarted = false;
let allowQuit = false;

function createWindow() {
    win = new BrowserWindow({
        webPreferences: {
            preload: path.join(__dirname, 'preload.js'),
            contextIsolation: true,
            nodeIntegration: false,
            sandbox: false,
        },
    });

    win.loadFile(path.join(__dirname, '../html/index.html'));

    win.on('close', (event) => {
        if (allowQuit) return;
        event.preventDefault();
        void finalizeAndQuit();
    });

    win.on('closed', () => {
        win = null;
    });
}

function postJson(pathname, payload = {}, transport = net, method = "POST") {
    return new Promise((resolve, reject) => {
        const request = transport.request({
            method,
            protocol: 'http:',
            hostname: '127.0.0.1',
            port: API_PORT,
            path: pathname,
        });

        request.setHeader('Content-Type', 'application/json');

        let finished = false;
        const timeout = pathname === "/shutdown" ? null : setTimeout(() => {
            if (finished) return;
            finished = true;
            request.abort();
            reject(new Error(`Python request timed out: ${pathname}`));
        }, REQUEST_TIMEOUT_MS);

        const finish = (callback, value) => {
            if (finished) return;
            finished = true;
            clearTimeout(timeout);
            callback(value);
        };

        request.on('response', (response) => {
            let body = '';

            response.on('data', (chunk) => {
                body += chunk.toString();
            });

            response.on('end', () => {
                const result = {
                    statusCode: response.statusCode,
                    body,
                };

                if (response.statusCode >= 200 && response.statusCode < 300) {
                    finish(resolve, result);
                } else {
                    finish(
                        reject,
                        Object.assign(new Error(
                            `Python returned ${response.statusCode} for ${pathname}: ${body}`
                        ), {statusCode: response.statusCode})
                    );
                }
            });

            response.on('error', (error) => {
                finish(reject, error);
            });
        });

        request.on('error', (error) => {
            finish(reject, error);
        });

        if (method !== "GET") request.write(JSON.stringify(payload));
        request.end();
    });
}

// Only the app's own main frame may forward an approval decision.
ipcMain.handle('approval-decision', async (event, decision) => {
    const expectedURL = pathToFileURL(path.join(__dirname, '../html/index.html')).href;
    if (!win || event.sender !== win.webContents ||
        event.senderFrame !== win.webContents.mainFrame || event.senderFrame.url !== expectedURL) {
        return {ok: false, status: 403};
    }
    if (!decision || typeof decision.id !== 'string' ||
        !/^[A-Za-z0-9_-]{1,128}$/.test(decision.id) ||
        typeof decision.token !== 'string' || decision.token.length > 128 ||
        typeof decision.allow !== 'boolean') return {ok: false, status: 400};
    try {
        // Chromium net.request can attach Sec-Fetch-* headers even in the
        // main process. Use Node HTTP for this privileged loopback request;
        // the backend deliberately rejects requests bearing browser metadata.
        const result = await postJson(`/approvals/${decision.id}/decision`,
            {token: decision.token, allow: decision.allow}, http);
        return {ok: true, status: result.statusCode};
    } catch (error) {
        return {ok: false, status: error.statusCode || 0};
    }
});

// Keep persistent tool permissions behind the same trusted main-frame boundary.
function trustedSettingsFrame(event) {
    const expectedURL = pathToFileURL(path.join(__dirname, '../html/index.html')).href;
    return win && event.sender === win.webContents &&
        event.senderFrame === win.webContents.mainFrame && event.senderFrame.url === expectedURL;
}

let settingsWrites = Promise.resolve();
ipcMain.handle('run-settings-read', async (event) => {
    if (!trustedSettingsFrame(event)) throw new Error("Untrusted settings request");
    await settingsWrites.catch(() => {});
    const result = await postJson('/settings', {}, http, 'GET');
    return JSON.parse(result.body);
});
ipcMain.handle('memory-graph-search', async (event, query) => {
    if (!trustedSettingsFrame(event) || typeof query !== 'string' || !query.trim() || query.length > 500)
        throw new Error("Untrusted or invalid memory request");
    const result = await postJson('/memory/graph?query=' + encodeURIComponent(query), {}, http, 'GET');
    return JSON.parse(result.body);
});
ipcMain.handle('memory-graph-browse', async (event, options) => {
    if (!trustedSettingsFrame(event) || !options || typeof options !== 'object' ||
        typeof options.query !== 'string' || options.query.length > 500 ||
        typeof options.type !== 'string' || options.type.length > 32 ||
        !Number.isSafeInteger(options.offset) || options.offset < 0 ||
        !Number.isSafeInteger(options.limit) || options.limit < 1 || options.limit > 60)
        throw new Error("Untrusted or invalid memory request");
    const params = new URLSearchParams({query: options.query, entity_type: options.type,
        offset: String(options.offset), limit: String(options.limit)});
    const result = await postJson('/memory/graph/entities?' + params, {}, http, 'GET');
    return JSON.parse(result.body);
});
ipcMain.handle('memory-graph-entity', async (event, entityId) => {
    if (!trustedSettingsFrame(event) || typeof entityId !== 'string' || !/^[0-9a-f]{32}$/.test(entityId))
        throw new Error("Untrusted or invalid entity request");
    const result = await postJson('/memory/graph/entity?entity_id=' + encodeURIComponent(entityId), {}, http, 'GET');
    return JSON.parse(result.body);
});
ipcMain.handle('run-settings-write', (event, changes) => {
    if (!trustedSettingsFrame(event) || shutdownStarted) throw new Error("Settings update unavailable");
    settingsWrites = settingsWrites.catch(() => {}).then(async () => {
        const result = await postJson('/settings', changes, http);
        return JSON.parse(result.body);
    });
    return settingsWrites;
});

async function finalizeAndQuit() {
    if (shutdownStarted) return;
    shutdownStarted = true;
    if (win) win.setTitle("Saving chats and finalizing memory…");

    try {
        await settingsWrites.catch(error => console.error("Pending settings write failed:", error));
        // One Python request performs save -> final summary/profile update -> prune.
        const result = await postJson('/shutdown');
        console.log(`Shutdown status: ${result.statusCode}`);
    } catch (error) {
        // Do not trap the Electron process forever if Python is unavailable.
        console.error(`Python shutdown failed: ${error.message}`);
    } finally {
        allowQuit = true;
        app.quit();
    }
}

app.whenReady().then(() => {
    createWindow();

    app.on('activate', () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            createWindow();
        }
    });
});

// Catch every normal quit path, not only closing the last window.
app.on('before-quit', (event) => {
    if (allowQuit) return;

    event.preventDefault();
    void finalizeAndQuit();
});

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        app.quit();
    }
});