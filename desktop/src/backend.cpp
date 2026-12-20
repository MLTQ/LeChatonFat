#include "backend.h"

#include <QClipboard>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QRegularExpression>
#include <QSet>
#include <QStandardPaths>
#include <QUrl>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

Backend::Backend(const QString &repoRootOverride, QObject *parent) : QObject(parent) {
    if (!repoRootOverride.isEmpty()) {
        m_repoRoot = repoRootOverride;
    } else if (!qEnvironmentVariableIsEmpty("LECHATON_ROOT")) {
        m_repoRoot = qEnvironmentVariable("LECHATON_ROOT");
    } else {
        const QString defaultRoot = QDir::homePath() + "/Code/LeChatonFat";
        m_repoRoot = QFileInfo::exists(defaultRoot) ? defaultRoot : QDir::currentPath();
    }

    resolveBinaries();

    m_server.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_server, &QProcess::readyReadStandardOutput, this, [this] {
        appendLog(QString::fromUtf8(m_server.readAllStandardOutput()));
    });
    connect(&m_server, &QProcess::started, this, [this] {
        m_statusText = tr("Starting…");
        m_healthy = false;
        m_modelLoaded = false;
        m_modelState = m_startUnloaded ? "unloaded" : "loading";
        m_modelOpInFlight = false;
        emit serverChanged();
    });
    connect(&m_server, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        m_healthy = false;
        m_modelLoaded = false;
        m_modelState = "unloaded";
        m_modelOpInFlight = false;
        disconnectLiveStream();
        m_statusText = (st == QProcess::NormalExit && code == 0)
                           ? tr("Stopped")
                           : tr("Exited (%1)").arg(code);
        appendLog(QString("[lechaton] server stopped (exit=%1)\n").arg(code));
        emit serverChanged();
    });
    connect(&m_server, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        m_healthy = false;
        m_modelLoaded = false;
        m_modelState = "unloaded";
        m_modelOpInFlight = false;
        disconnectLiveStream();
        m_statusText = tr("Failed: %1").arg(m_server.errorString());
        appendLog(QString("[lechaton] process error: %1\n").arg(m_server.errorString()));
        emit serverChanged();
    });

    connect(&m_gpuProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus) {
        if (code != 0) return;
        QVariantList list;
        const auto lines = QString::fromUtf8(m_gpuProc.readAllStandardOutput()).split('\n', Qt::SkipEmptyParts);
        for (const QString &line : lines) {
            const auto cols = line.split(',');
            if (cols.size() < 5) continue;
            QVariantMap g;
            g["index"] = cols[0].trimmed().toInt();
            g["name"] = cols[1].trimmed().remove("NVIDIA GeForce ");
            g["usedMiB"] = cols[2].trimmed().toInt();
            g["totalMiB"] = cols[3].trimmed().toInt();
            g["util"] = cols[4].trimmed().toInt();
            list.push_back(g);
        }
        m_gpus = list;
        emit gpusChanged();
    });

    m_spaceProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_spaceProc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_spaceProc.readAllStandardOutput());
        appendLog(chunk);
        const auto lines = chunk.split('\n', Qt::SkipEmptyParts);
        if (!lines.isEmpty()) {
            m_spaceBuildStatus = lines.last().trimmed();
            emit spaceChanged();
        }
    });
    connect(&m_spaceProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        m_spaceBuildBusy = false;
        if (st == QProcess::NormalExit && code == 0) {
            m_spaceBuildStatus = tr("262K Space Map built!");
            discoverModels();
        } else {
            m_spaceBuildStatus = tr("Space build failed (exit %1)").arg(code);
        }
        emit spaceChanged();
    });

    m_xenoProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_xenoProc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_xenoProc.readAllStandardOutput());
        appendLog(chunk);
        const auto lines = chunk.split('\n', Qt::SkipEmptyParts);
        if (!lines.isEmpty()) {
            m_xenobraneFitStatus = lines.last().trimmed();
            emit xenobraneChanged();
        }
    });
    connect(&m_xenoProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus st) {
        m_xenobraneFitBusy = false;
        if (st == QProcess::NormalExit && code == 0) {
            m_xenobraneFitStatus = tr("Plato's Key calibrated & ready!");
            discoverModels();
            emit xenobranePackRebuilt();
        } else {
            m_xenobraneFitStatus = tr("Xenobrane fit failed (exit %1)").arg(code);
        }
        emit xenobraneChanged();
    });

    m_gpuTimer.setInterval(2000);
    connect(&m_gpuTimer, &QTimer::timeout, this, &Backend::pollGpus);
    m_gpuTimer.start();

    m_healthTimer.setInterval(1500);
    connect(&m_healthTimer, &QTimer::timeout, this, &Backend::pollHealth);
    m_healthTimer.start();

    m_liveReconnectTimer.setSingleShot(true);
    connect(&m_liveReconnectTimer, &QTimer::timeout, this, [this] {
        if (m_healthy && !m_liveReply) connectLiveStream();
    });
    m_liveEmitTimer.setSingleShot(true);
    connect(&m_liveEmitTimer, &QTimer::timeout, this, [this] {
        if (m_liveEmitPending) {
            m_liveEmitPending = false;
            emit liveOutputChanged();
        }
    });

    discoverModels();
    loadSavedAffectState();
    loadLocalSteeringVectors();
    pollGpus();
    pollHealth();
}

Backend::~Backend() {
    disconnectLiveStream();
    for (QProcess *p : {&m_gpuProc, &m_spaceProc, &m_xenoProc}) {
        if (p->state() != QProcess::NotRunning) {
            p->kill();
            p->waitForFinished(500);
        }
    }
    if (running()) {
        m_server.terminate();
        if (!m_server.waitForFinished(2500)) {
            m_server.kill();
            m_server.waitForFinished(1000);
        }
    }
}

void Backend::resolveBinaries() {
    const QStringList serveCandidates = {
        m_repoRoot + "/build/apps/serve/lechaton-serve",
        QStandardPaths::findExecutable("lechaton-serve"),
    };
    for (const QString &c : serveCandidates) {
        if (!c.isEmpty() && QFileInfo::exists(c)) {
            m_serveBinary = c;
            break;
        }
    }
}

QString Backend::resolvePythonBinary() const {
    if (!qEnvironmentVariableIsEmpty("LECHATON_PYTHON")) {
        const QString envPy = qEnvironmentVariable("LECHATON_PYTHON");
        if (QFileInfo::exists(envPy)) return envPy;
    }
    const QStringList cands = {
        m_repoRoot + "/.venv/bin/python",
        QDir::homePath() + "/Code/Whalord/.venv/bin/python",
        QDir::homePath() + "/Code/Qwunner/.venv/bin/python",
        QStandardPaths::findExecutable("python3"),
    };
    for (const QString &c : cands) {
        if (!c.isEmpty() && QFileInfo::exists(c)) return c;
    }
    return QStringLiteral("python3");
}

QString Backend::vocabPath() const {
    if (m_modelDir.isEmpty()) return {};
    const QString cand = m_modelDir + "/tekken.json";
    return QFileInfo::exists(cand) ? cand : QString();
}

void Backend::discoverModels() {
    QStringList foundModels;
    QStringList foundSpaces = {QString()};
    QStringList foundTapLenses;
    QStringList foundXeno;

    QStringList searchRoots = {
        m_repoRoot + "/models",
        m_repoRoot + "/results/space",
        m_repoRoot + "/results/xenobrane",
        QDir::homePath() + "/models",
    };
    const QString envModels = qEnvironmentVariable("LECHATON_MODELS_DIR");
    if (!envModels.isEmpty()) searchRoots.push_back(envModels);

    QSet<QString> seenCanonical;
    for (const QString &root : searchRoots) {
        QDir d(root);
        if (!d.exists()) continue;

        for (const QFileInfo &fi : d.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot)) {
            if (QFileInfo::exists(fi.absoluteFilePath() + "/params.json") &&
                QFileInfo::exists(fi.absoluteFilePath() + "/tekken.json")) {
                const QString canon = fi.canonicalFilePath();
                if (!seenCanonical.contains(canon)) {
                    seenCanonical.insert(canon);
                    foundModels.push_back(fi.absoluteFilePath());
                }
            }
        }
        for (const QFileInfo &fi : d.entryInfoList({"*.bin"}, QDir::Files, QDir::Name)) {
            const QString canon = fi.canonicalFilePath();
            if (seenCanonical.contains(canon)) continue;
            if (fi.fileName().endsWith("-space.bin", Qt::CaseInsensitive) ||
                fi.fileName().endsWith("_space.bin", Qt::CaseInsensitive)) {
                seenCanonical.insert(canon);
                foundSpaces.push_back(fi.absoluteFilePath());
            } else if (fi.fileName().endsWith("-taplens.bin", Qt::CaseInsensitive) ||
                       fi.fileName().endsWith("_taplens.bin", Qt::CaseInsensitive)) {
                seenCanonical.insert(canon);
                foundTapLenses.push_back(fi.absoluteFilePath());
            } else if (fi.fileName().endsWith("-xenobrane.bin", Qt::CaseInsensitive) ||
                       fi.fileName().endsWith("_xenobrane.bin", Qt::CaseInsensitive)) {
                seenCanonical.insert(canon);
                foundXeno.push_back(fi.absoluteFilePath());
            }
        }
    }

    auto xenoRank = [](const QString &path) -> int {
        const QString fn = QFileInfo(path).fileName().toLower();
        if (fn.contains("fhk-10k") || fn.contains("fhk_10k") || fn.contains("fhk-10000")) return 0;
        if (fn.contains("fhk")) return 1;
        return 2;
    };
    std::stable_sort(foundXeno.begin(), foundXeno.end(), [&](const QString &a, const QString &b) {
        const int ra = xenoRank(a), rb = xenoRank(b);
        return (ra != rb) ? (ra < rb) : (QFileInfo(a).fileName() < QFileInfo(b).fileName());
    });

    m_models = foundModels;
    m_spacePacks = foundSpaces;
    m_tapLensPacks = foundTapLenses;
    m_xenobranePacks = foundXeno;
    emit discoveryChanged();

    if ((m_modelDir.isEmpty() || !m_models.contains(m_modelDir)) && !m_models.isEmpty()) {
        setModelDir(m_models.first());
    }
    if ((m_spacePath.isEmpty() || !m_spacePacks.contains(m_spacePath)) && m_spacePacks.size() > 1) {
        m_spacePath = m_spacePacks[1];
    }
    if ((m_xenobranePath.isEmpty() || !m_xenobranePacks.contains(m_xenobranePath)) && !m_xenobranePacks.isEmpty()) {
        m_xenobranePath = m_xenobranePacks.first();
    }
    resolveTapLensForSpace();
    emit spaceChanged();
    emit xenobraneChanged();
}

void Backend::resolveTapLensForSpace() {
    QString chosen;
    if (!m_spacePath.isEmpty()) {
        QString cand = m_spacePath;
        if (cand.endsWith("-space.bin", Qt::CaseInsensitive)) {
            cand.replace(cand.size() - 10, 10, "-taplens.bin");
        } else if (cand.endsWith("_space.bin", Qt::CaseInsensitive)) {
            cand.replace(cand.size() - 10, 10, "_taplens.bin");
        }
        if (QFileInfo::exists(cand)) chosen = cand;
    }
    if (chosen.isEmpty() && !m_tapLensPacks.isEmpty()) {
        chosen = m_tapLensPacks.first();
    }
    m_tapLensPath = chosen;
}

void Backend::setSpacePath(const QString &v) {
    if (m_spacePath == v) return;
    m_spacePath = v;
    resolveTapLensForSpace();
    emit spaceChanged();
}

void Backend::setXenobranePath(const QString &v) {
    if (m_xenobranePath == v) return;
    m_xenobranePath = v;
    emit xenobraneChanged();
}

void Backend::setModelDir(const QString &v) {
    if (m_modelDir == v) return;
    m_modelDir = v;
    emit configChanged();
    updateInspectSummary();
}

void Backend::setHost(const QString &v) {
    if (m_host == v) return;
    m_host = v;
    disconnectLiveStream();
    emit configChanged();
}

void Backend::setPort(int v) {
    if (m_port == v) return;
    m_port = v;
    disconnectLiveStream();
    emit configChanged();
}

void Backend::setMaxCtx(int v) {
    if (m_maxCtx == v) return;
    m_maxCtx = v;
    emit configChanged();
    updateInspectSummary();
}

void Backend::setSpineFp8(bool v) { if (m_spineFp8 != v) { m_spineFp8 = v; emit configChanged(); } }
void Backend::setGdpFp8(bool v) { if (m_gdpFp8 != v) { m_gdpFp8 = v; emit configChanged(); } }
void Backend::setLmHeadFp8(bool v) { if (m_lmHeadFp8 != v) { m_lmHeadFp8 = v; emit configChanged(); } }
void Backend::setSpecMtp(bool v) { if (m_specMtp != v) { m_specMtp = v; emit configChanged(); } }
void Backend::setMtpSteps(int v) {
    v = std::clamp(v, 1, 3);
    if (m_mtpSteps != v) { m_mtpSteps = v; emit configChanged(); }
}
void Backend::setL2Gb(int v) {
    v = std::clamp(v, 4, 64);
    if (m_l2Gb != v) { m_l2Gb = v; emit configChanged(); }
}
void Backend::setStickyBias(double v) {
    v = std::clamp(v, 0.0, 2.0);
    if (!qFuzzyCompare(m_stickyBias + 1.0, v + 1.0)) { m_stickyBias = v; emit configChanged(); }
}
void Backend::setStartUnloaded(bool v) { if (m_startUnloaded != v) { m_startUnloaded = v; emit configChanged(); } }
void Backend::setAutoLoad(bool v) { if (m_autoLoad != v) { m_autoLoad = v; emit configChanged(); } }
void Backend::setReasoningEffort(const QString &v) {
    if (m_reasoningEffort != v) { m_reasoningEffort = v; emit configChanged(); }
}

void Backend::setAutoThink(bool v) {
    if (m_autoThink == v) return;
    m_autoThink = v;
    emit configChanged();
    pushLiveAutoThink();
}

void Backend::pushLiveAutoThink() {
    if (!m_healthy) return;
    QJsonObject body{{"enabled", m_autoThink}};
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/auto_think").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(2000);
    const bool desired = m_autoThink;
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, desired] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            appendLog(QString("[lechaton] auto-think -> %1 (live)\n").arg(desired ? "ON" : "OFF"));
        } else {
            const int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
            if (status == 404) {
                appendLog("[lechaton] live auto-think toggle requires restarting lechaton-serve\n");
            } else {
                appendLog(QString("[lechaton] auto-think update failed: %1\n").arg(reply->errorString()));
            }
        }
    });
}

void Backend::syncAutoThinkFromServer() {
    if (!m_healthy) return;
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/auto_think").arg(m_host).arg(m_port)));
    req.setTransferTimeout(1500);
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) return;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        if (!obj.contains("enabled")) return;
        const bool serverVal = obj.value("enabled").toBool(m_autoThink);
        if (m_autoThink != serverVal) {
            m_autoThink = serverVal;
            emit configChanged();
        }
    });
}

QStringList Backend::buildServeArgs() const {
    QStringList args;
    if (!m_modelDir.isEmpty()) args << "--model-dir" << m_modelDir;
    args << "--host" << m_host;
    args << "--port" << QString::number(m_port);
    args << "--max-ctx" << QString::number(m_maxCtx);
    args << (m_spineFp8 ? "--spine-fp8" : "--spine-bf16");
    args << (m_gdpFp8 ? "--gdp-fp8" : "--gdp-bf16");
    args << (m_lmHeadFp8 ? "--lm-head-fp8" : "--lm-head-bf16");
    args << (m_specMtp ? "--spec-mtp" : "--no-spec-mtp");
    if (m_specMtp) args << "--mtp-steps" << QString::number(m_mtpSteps);
    args << "--l2-gb" << QString::number(m_l2Gb);
    if (m_stickyBias > 1e-4) args << "--sticky-bias" << QString::number(m_stickyBias, 'f', 2);
    args << "--tap-socket" << m_tapSocket;
    args << "--vectors-dir" << (m_repoRoot + "/results/steering");
    if (m_startUnloaded) args << "--start-unloaded";
    args << (m_autoLoad ? "--auto-load" : "--no-auto-load");
    args << (m_autoThink ? "--auto-think" : "--no-auto-think");
    return args;
}

QString Backend::cliPreview() const {
    const QString bin = m_serveBinary.isEmpty() ? QStringLiteral("lechaton-serve") : m_serveBinary;
    return bin + " " + buildServeArgs().join(' ');
}

void Backend::updateInspectSummary() {
    if (m_modelDir.isEmpty()) {
        m_inspectSummary = tr("Select a Mistral 5 NemoChonk checkpoint directory.");
        emit inspectChanged();
        return;
    }
    QFile f(m_modelDir + "/params.json");
    if (!f.open(QIODevice::ReadOnly)) {
        m_inspectSummary = tr("params.json not found in %1").arg(m_modelDir);
        emit inspectChanged();
        return;
    }
    const auto obj = QJsonDocument::fromJson(f.readAll()).object();
    const int dim = obj.value("dim").toInt(3072);
    const int nLayers = obj.value("n_layers").toInt(40);
    const int vocab = obj.value("vocab_size").toInt(262144);
    const auto moe = obj.value("moe").toObject();
    const int nExp = moe.value("num_experts").toInt(128);
    const int topK = moe.value("num_experts_per_tok").toInt(4);
    const auto wr = obj.value("wide_residual").toObject();
    const int nStreams = wr.value("num_residuals").toInt(3);

    const QString ctxLabel = (m_maxCtx >= 1048576 && (m_maxCtx % 1048576) == 0)
                                 ? QString("%1M").arg(m_maxCtx / 1048576)
                                 : QString("%1K").arg(m_maxCtx / 1024);
    QStringList lines;
    lines << QString("Arch:   Mistral 5 NemoChonk-Nano-95B-A7B (40 blocks / %1 sublayers · %2-Stream Wide Resid)").arg(nLayers).arg(nStreams);
    lines << QString("Hidden: H=%1 · Vocab=%2 · Ctx=%3 (elastic)")
                 .arg(dim).arg(vocab).arg(ctxLabel);
    lines << QString("MoE:    %1 MXFP4 experts (top-%2 + shared) · FP8 spine + L1 VRAM / L2 RAM (%3 GiB)")
                 .arg(nExp).arg(topK).arg(m_l2Gb);
    lines << QString("Taps:   D0=L9 · D1=L19 · D2=L29 · D3=L39 -> %1").arg(m_tapSocket);
    m_inspectSummary = lines.join('\n');
    emit inspectChanged();
}

bool Backend::running() const {
    return m_server.state() != QProcess::NotRunning;
}

void Backend::toggleServer() {
    if (running()) stopServer();
    else startServer();
}

void Backend::startServer() {
    if (running()) return;
    resolveBinaries();
    if (m_serveBinary.isEmpty()) {
        m_statusText = tr("lechaton-serve not built");
        appendLog("[lechaton] ERROR: lechaton-serve binary not found.\n");
        emit serverChanged();
        return;
    }
    if (m_modelDir.isEmpty()) {
        m_statusText = tr("Select a NemoChonk model");
        emit serverChanged();
        return;
    }
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    m_server.setProcessEnvironment(env);
    appendLog("$ " + cliPreview() + "\n");
    m_server.start(m_serveBinary, buildServeArgs());
}

void Backend::stopServer() {
    if (!running()) return;
    m_statusText = tr("Stopping…");
    emit serverChanged();
    m_server.terminate();
}

void Backend::restartServer() {
    if (running()) {
        connect(&m_server, &QProcess::finished, this, [this]() { startServer(); }, Qt::SingleShotConnection);
        stopServer();
    } else {
        startServer();
    }
}

void Backend::loadModel() {
    if (!m_healthy || m_modelOpInFlight || m_modelLoaded) return;
    m_modelOpInFlight = true;
    m_modelState = "loading";
    m_statusText = tr("Loading…");
    emit serverChanged();
    appendLog("[loader] POST /v1/load — loading NemoChonk weights onto GPU...\n");

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/load").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(300000);
    auto *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_modelOpInFlight = false;
        const QByteArray raw = reply->readAll();
        if (reply->error() == QNetworkReply::NoError) {
            const auto obj = QJsonDocument::fromJson(raw).object();
            const double ms = obj.value("load_ms").toDouble();
            const bool already = obj.value("already_loaded").toBool(false);
            appendLog(already ? "[loader] model already loaded.\n"
                              : QString("[loader] model loaded in %1 s\n").arg(ms / 1000.0, 0, 'f', 2));
            m_modelLoaded = true;
            m_modelState = "loaded";
            m_statusText = tr("Ready :%1").arg(m_port);
        } else {
            appendLog("[loader] load failed: " + reply->errorString() + "\n");
            m_modelLoaded = false;
            m_modelState = "unloaded";
            m_statusText = tr("Unloaded :%1").arg(m_port);
        }
        reply->deleteLater();
        emit serverChanged();
        pollGpus();
        pollHealth();
    });
}

void Backend::unloadModel(bool force) {
    if (!m_healthy || m_modelOpInFlight || !m_modelLoaded) return;
    m_modelOpInFlight = true;
    m_modelState = "unloading";
    m_statusText = tr("Unloading…");
    emit serverChanged();
    appendLog("[loader] POST /v1/unload — evicting model weights from GPU...\n");

    QJsonObject body{{"force", force}};
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/unload").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(60000);
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        m_modelOpInFlight = false;
        const QByteArray raw = reply->readAll();
        if (reply->error() == QNetworkReply::NoError) {
            const auto obj = QJsonDocument::fromJson(raw).object();
            const double ms = obj.value("unload_ms").toDouble();
            appendLog(QString("[loader] model unloaded in %1 ms (VRAM released)\n").arg(ms, 0, 'f', 1));
            m_modelLoaded = false;
            m_modelState = "unloaded";
            m_statusText = tr("Unloaded :%1").arg(m_port);
        } else {
            appendLog("[loader] unload failed: " + reply->errorString() + "\n");
        }
        reply->deleteLater();
        emit serverChanged();
        pollGpus();
        pollHealth();
    });
}

void Backend::toggleModelLoaded() {
    if (!m_healthy || m_modelOpInFlight) return;
    if (m_modelLoaded) unloadModel(false);
    else loadModel();
}

void Backend::clearLogs() {
    m_logs.clear();
    emit logsChanged();
}

void Backend::copyCli() {
    if (auto *cb = QGuiApplication::clipboard()) cb->setText(cliPreview());
}

void Backend::pollGpus() {
    if (m_gpuProc.state() != QProcess::NotRunning) return;
    const QString smi = QStandardPaths::findExecutable("nvidia-smi");
    if (smi.isEmpty()) return;
    m_gpuProc.start(smi, {"--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"});
}

void Backend::pollHealth() {
    QNetworkRequest req(QUrl(QString("http://%1:%2/health").arg(m_host).arg(m_port)));
    req.setTransferTimeout(900);
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
            const bool newlyHealthy = !m_healthy;
            m_healthy = true;
            m_modelLayers = obj.value("model_layers").toInt(obj.value("layers").toInt(m_modelLayers));
            m_modelStreams = obj.value("model_streams").toInt(obj.value("streams").toInt(m_modelStreams));
            m_l1Slots = obj.value("l1_slots").toInt(m_l1Slots);
            m_l2Slots = obj.value("l2_slots").toInt(m_l2Slots);
            const bool loaded = obj.value("loaded").toBool(true);
            QString state = obj.value("state").toString(loaded ? "loaded" : "unloaded");
            if (m_modelOpInFlight && state != "loading" && state != "unloading") {
                state = m_modelState;
            }
            m_modelLoaded = loaded;
            m_modelState = state;
            if (m_modelState == "loading") m_statusText = tr("Loading…");
            else if (m_modelState == "unloading") m_statusText = tr("Unloading…");
            else if (!m_modelLoaded) m_statusText = tr("Unloaded :%1").arg(m_port);
            else m_statusText = tr("Ready :%1").arg(m_port);
            emit serverChanged();
            if (!m_liveReply && !m_liveReconnectTimer.isActive()) {
                connectLiveStream();
            }
            if (newlyHealthy) {
                m_needSyncSavedAffects = true;
                refreshSteering();
                syncAutoThinkFromServer();
            }
        } else if (m_healthy && !running()) {
            m_healthy = false;
            m_modelLoaded = false;
            m_modelState = "unloaded";
            m_modelOpInFlight = false;
            disconnectLiveStream();
            m_statusText = tr("Stopped");
            emit serverChanged();
        }
    });
}

void Backend::stopChat() {
    if (m_activeChatReply) m_activeChatReply->abort();
}

void Backend::clearChat() {
    stopChat();
    m_chatMessages.clear();
    m_probeReply.clear();
    m_probeReasoning.clear();
    m_probeMeta.clear();
    emit probeChanged();
}

void Backend::sendProbe(const QString &prompt, const QString &effortOverride) {
    const QString clean = prompt.trimmed();
    if (m_probeBusy || !m_healthy || clean.isEmpty()) return;
    m_probeBusy = true;
    m_probeReply.clear();
    m_probeReasoning.clear();
    m_probeMeta = tr("Generating…");

    QVariantMap userMsg{{"role", "user"}, {"content", clean}, {"reasoning", ""}, {"meta", ""}};
    QVariantMap asstMsg{{"role", "assistant"}, {"content", ""}, {"reasoning", ""}, {"meta", ""}};
    m_chatMessages.push_back(userMsg);
    const int asstIdx = static_cast<int>(m_chatMessages.size());
    m_chatMessages.push_back(asstMsg);
    emit probeChanged();

    QJsonArray msgArr;
    for (int i = 0; i < asstIdx; ++i) {
        const auto m = m_chatMessages[i].toMap();
        const QString role = m.value("role").toString();
        const QString content = m.value("content").toString();
        if (role == "assistant" && content.isEmpty()) continue;
        msgArr.append(QJsonObject{{"role", role}, {"content", content}});
    }

    const QString effort = effortOverride.isEmpty() ? m_reasoningEffort : effortOverride;
    QJsonObject body{
        {"messages", msgArr},
        {"reasoning_effort", effort},
        {"max_tokens", 4096},
        {"stream", true},
    };
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setRawHeader("Connection", "close");
    req.setTransferTimeout(0);
    auto timer = std::make_shared<QElapsedTimer>();
    timer->start();
    auto sseBuf = std::make_shared<QByteArray>();
    auto tokCount = std::make_shared<int>(0);

    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    m_activeChatReply = reply;
    connect(reply, &QNetworkReply::readyRead, this, [this, reply, timer, sseBuf, tokCount, asstIdx] {
        sseBuf->append(reply->readAll());
        while (true) {
            const int nl = sseBuf->indexOf('\n');
            if (nl < 0) break;
            const QByteArray line = sseBuf->left(nl).trimmed();
            sseBuf->remove(0, nl + 1);
            if (!line.startsWith("data: ")) continue;
            const QByteArray payload = line.mid(6);
            if (payload == "[DONE]") continue;
            const auto obj = QJsonDocument::fromJson(payload).object();
            const auto choices = obj.value("choices").toArray();
            if (choices.isEmpty()) continue;
            const auto delta = choices.first().toObject().value("delta").toObject();
            bool changed = false;
            if (delta.contains("reasoning_content")) {
                m_probeReasoning.append(delta.value("reasoning_content").toString());
                (*tokCount)++;
                changed = true;
            }
            if (delta.contains("content")) {
                m_probeReply.append(delta.value("content").toString());
                (*tokCount)++;
                changed = true;
            }
            if (changed && asstIdx < m_chatMessages.size()) {
                const double secs = std::max(0.001, timer->elapsed() / 1000.0);
                m_probeMeta = tr("%1 tok · %2 tok/s").arg(*tokCount).arg(*tokCount / secs, 0, 'f', 1);
                auto m = m_chatMessages[asstIdx].toMap();
                m["reasoning"] = m_probeReasoning;
                m["content"] = m_probeReply;
                m["meta"] = m_probeMeta;
                m_chatMessages[asstIdx] = m;
                emit probeChanged();
            }
        }
    });
    connect(reply, &QNetworkReply::finished, this, [this, reply, timer, sseBuf, tokCount, asstIdx] {
        if (m_activeChatReply == reply) m_activeChatReply = nullptr;
        sseBuf->append(reply->readAll());
        reply->deleteLater();
        m_probeBusy = false;
        const double secs = std::max(0.001, timer->elapsed() / 1000.0);
        if (reply->error() == QNetworkReply::OperationCanceledError) {
            m_probeMeta = tr("Stopped · %1 tok (%2 s)").arg(*tokCount).arg(secs, 0, 'f', 1);
        } else if (reply->error() != QNetworkReply::NoError) {
            QString err = QJsonDocument::fromJson(*sseBuf).object()
                              .value("error").toObject().value("message").toString();
            if (err.isEmpty()) err = reply->errorString();
            m_probeMeta = tr("Error: %1").arg(err);
        } else {
            m_probeMeta = tr("%1 tok in %2 s (%3 tok/s)")
                              .arg(*tokCount)
                              .arg(secs, 0, 'f', 2)
                              .arg(*tokCount / secs, 0, 'f', 1);
            const QString atTier = QString::fromUtf8(reply->rawHeader("X-Auto-Think-Tier")).trimmed();
            if (!atTier.isEmpty()) {
                const int atBudget = QString::fromUtf8(reply->rawHeader("X-Auto-Think-Budget")).toInt();
                m_probeMeta += (atBudget > 0)
                    ? tr(" · auto: %1 (%2t)").arg(atTier).arg(atBudget)
                    : tr(" · auto: %1").arg(atTier);
            }
        }
        if (asstIdx < m_chatMessages.size()) {
            auto m = m_chatMessages[asstIdx].toMap();
            m["meta"] = m_probeMeta;
            m_chatMessages[asstIdx] = m;
        }
        emit probeChanged();
    });
}

// ── Affect Lab (40L / 3-Stream Wide Residual Steering) ───────────────────────────────────────────

void Backend::loadSavedAffectState() {
    const QString path = QDir::homePath() + "/.config/lechaton/affect_state.json";
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return;
    m_savedAffectState = QJsonDocument::fromJson(f.readAll()).object();
}

void Backend::saveAffectState() const {
    const QString dirPath = QDir::homePath() + "/.config/lechaton";
    QDir().mkpath(dirPath);
    QFile f(dirPath + "/affect_state.json");
    if (f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        f.write(QJsonDocument(m_savedAffectState).toJson(QJsonDocument::Indented));
    }
}

void Backend::loadLocalSteeringVectors() {
    const QString vecDir = m_repoRoot + "/results/steering";
    QDir d(vecDir);
    if (!d.exists()) return;

    const int L = std::max(1, m_modelLayers);
    const int S = std::max(1, m_modelStreams);
    const int fullMask = (1 << S) - 1;
    QVariantList list;
    int activeCnt = 0;

    for (const QFileInfo &fi : d.entryInfoList({"*.json"}, QDir::Files, QDir::Name)) {
        QFile f(fi.absoluteFilePath());
        if (!f.open(QIODevice::ReadOnly)) continue;
        const QJsonObject obj = QJsonDocument::fromJson(f.readAll()).object();
        const QString slug = obj.value("slug").toString(fi.baseName());
        const QJsonObject saved = m_savedAffectState.value(slug).toObject();
        const double strength = saved.contains("strength") ? saved.value("strength").toDouble(0.0)
                                                           : obj.value("strength").toDouble(0.0);
        const int l0 = saved.contains("layer_start") ? saved.value("layer_start").toInt()
                                                     : obj.value("layer_start").toInt(16);
        const int rawL1 = saved.contains("layer_end") ? saved.value("layer_end").toInt()
                                                      : obj.value("layer_end").toInt(28);
        const int l1 = (rawL1 < 0) ? (L - 1) : rawL1;
        const int mask = saved.contains("stream_mask") ? saved.value("stream_mask").toInt(fullMask)
                                                       : obj.value("stream_mask").toInt(fullMask);
        if (std::abs(strength) >= 0.02) ++activeCnt;

        const QJsonArray vecArr = obj.value("vector").toArray();
        const int n = vecArr.size();
        struct Cand { double av; double v; int ch; };
        std::vector<Cand> top;
        for (int i = 0; i < n; ++i) {
            const double v = vecArr[i].toDouble();
            const double av = std::abs(v);
            if (av <= 1e-8) continue;
            if (top.size() < 4) {
                top.push_back({av, v, i});
                std::sort(top.begin(), top.end(), [](const Cand &a, const Cand &b) { return a.av > b.av; });
            } else if (av > top.back().av) {
                top.back() = {av, v, i};
                std::sort(top.begin(), top.end(), [](const Cand &a, const Cand &b) { return a.av > b.av; });
            }
        }
        QStringList parts;
        for (const auto &c : top) {
            parts << QString("ch%1 (%2%3)").arg(c.ch).arg(c.v >= 0 ? "+" : "").arg(c.v, 0, 'f', 2);
        }
        QString topStr = parts.join("  ·  ");
        if (!topStr.isEmpty()) {
            QStringList sl;
            for (int s = 0; s < S; ++s) if ((mask >> s) & 1) sl << QString::number(s);
            topStr += QString("  [L%1–L%2 · S%3]").arg(l0).arg(l1).arg(sl.join(","));
        }

        QVariantMap item;
        item["slug"] = slug;
        item["label"] = obj.value("label").toString(slug);
        item["opposite"] = obj.value("opposite").toString("Opposite");
        item["description"] = obj.value("description").toString();
        item["snr"] = obj.value("snr").toDouble(0.0);
        item["strength"] = strength;
        item["layer_start"] = l0;
        item["layer_end"] = l1;
        item["stream_mask"] = mask;
        item["rms_distributed"] = obj.value("rms_distributed").toBool(true);
        item["top_neurons"] = topStr;
        item["dim"] = n;
        list.push_back(item);
    }
    m_steeringVectors = list;
    m_steeringActiveCount = activeCnt;
    emit steeringChanged();
}

void Backend::syncSavedAffectsToServer() {
    if (!m_healthy) return;
    for (const auto &v : m_steeringVectors) {
        const auto m = v.toMap();
        const QString slug = m.value("slug").toString();
        if (!m_savedAffectState.contains(slug)) continue;
        const QJsonObject saved = m_savedAffectState.value(slug).toObject();
        const double st = saved.value("strength").toDouble(0.0);
        const int l0 = saved.value("layer_start").toInt(m.value("layer_start").toInt());
        const int l1 = saved.value("layer_end").toInt(m.value("layer_end").toInt());
        const int mask = saved.value("stream_mask").toInt(m.value("stream_mask", 7).toInt());
        if (std::abs(st - m.value("strength").toDouble()) > 1e-3 ||
            l0 != m.value("layer_start").toInt() || l1 != m.value("layer_end").toInt() ||
            mask != m.value("stream_mask").toInt()) {
            updateSteering(slug, st, l0, l1, mask);
        }
    }
}

void Backend::applySteeringJson(const QJsonObject &obj) {
    m_modelLayers = obj.value("layers").toInt(m_modelLayers);
    m_modelStreams = obj.value("streams").toInt(m_modelStreams);
    m_steeringActiveCount = obj.value("active_count").toInt();
    if (obj.contains("apply_ms")) m_steeringApplyMs = obj.value("apply_ms").toDouble();
    QVariantList list;
    for (const auto &v : obj.value("vectors").toArray()) {
        list.push_back(v.toObject().toVariantMap());
    }
    m_steeringVectors = list;
    emit steeringChanged();
    if (m_needSyncSavedAffects) {
        m_needSyncSavedAffects = false;
        syncSavedAffectsToServer();
    }
}

void Backend::clearSteeringStatus() {
    m_steeringStatus.clear();
    emit steeringChanged();
}

void Backend::discoverAffect(const QString &label, const QString &cue) {
    const QString cleanLabel = label.trimmed();
    if (!m_healthy || m_steeringBusy || cleanLabel.isEmpty()) return;

    QString slug = cleanLabel.toLower();
    slug.replace(QRegularExpression("[^a-z0-9]+"), "_");
    slug.remove(QRegularExpression("^_+|_+$"));
    if (slug.isEmpty()) slug = "affect";

    QString posName = cleanLabel;
    QString oppName = "Detached / Neutral";
    if (cleanLabel.contains('/')) {
        const auto parts = cleanLabel.split('/');
        posName = parts[0].trimmed();
        if (parts.size() > 1 && !parts[1].trimmed().isEmpty()) oppName = parts[1].trimmed();
    } else if (cue.contains(" vs ", Qt::CaseInsensitive)) {
        const auto parts = cue.split(" vs ", Qt::KeepEmptyParts, Qt::CaseInsensitive);
        if (parts.size() > 1 && !parts[1].trimmed().isEmpty()) oppName = parts[1].trimmed();
    }

    const QString cueClause = cue.trimmed().isEmpty() ? posName : cue.trimmed();
    QJsonArray posArr{
        QString("Answer in a deeply %1 voice (%2): What do you notice first thing in the morning?").arg(posName, cueClause),
        QString("Answer in a deeply %1 voice (%2): Describe a sudden rainstorm over the city.").arg(posName, cueClause),
        QString("Answer in a deeply %1 voice (%2): A friend just showed you a strange old key.").arg(posName, cueClause),
        QString("Answer in a deeply %1 voice (%2): Your train was delayed by twenty minutes.").arg(posName, cueClause),
        QString("Answer in a deeply %1 voice (%2): Someone asks for advice on starting a hard project.").arg(posName, cueClause),
        QString("Answer in a deeply %1 voice (%2): You just finished cooking a new recipe.").arg(posName, cueClause),
    };
    QJsonArray negArr{
        QString("Answer in a %1 voice without any %2: What do you notice first thing in the morning?").arg(oppName, posName),
        QString("Answer in a %1 voice without any %2: Describe a sudden rainstorm over the city.").arg(oppName, posName),
        QString("Answer in a %1 voice without any %2: A friend just showed you a strange old key.").arg(oppName, posName),
        QString("Answer in a %1 voice without any %2: Your train was delayed by twenty minutes.").arg(oppName, posName),
        QString("Answer in a %1 voice without any %2: Someone asks for advice on starting a hard project.").arg(oppName, posName),
        QString("Answer in a %1 voice without any %2: You just finished cooking a new recipe.").arg(oppName, posName),
    };

    m_steeringBusy = true;
    m_steeringStatus = tr("Discovering '%1' on live NemoChonk 3-stream Wide Residual…").arg(posName);
    emit steeringChanged();

    const int extLayer = std::clamp(static_cast<int>(m_modelLayers * 0.58), 1, std::max(1, m_modelLayers - 2));
    const int l0 = std::clamp(static_cast<int>(m_modelLayers * 0.40), 0, m_modelLayers - 1);
    const int l1 = std::clamp(static_cast<int>(m_modelLayers * 0.70), l0, m_modelLayers - 1);
    QJsonObject body{
        {"slug", slug},
        {"label", posName},
        {"opposite", oppName},
        {"description", cue.trimmed()},
        {"positive", posArr},
        {"negative", negArr},
        {"layer", extLayer},
        {"layer_start", l0},
        {"layer_end", l1},
        {"stream_mask", (1 << std::max(1, m_modelStreams)) - 1},
        {"rms_distributed", true},
        {"strength", 0.0},
    };
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering/extract").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setTransferTimeout(180000);
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply, slug] {
        reply->deleteLater();
        m_steeringBusy = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_steeringStatus = tr("Discover failed: %1").arg(reply->errorString());
            emit steeringChanged();
            return;
        }
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        m_steeringStatus = tr("Discovered '%1' on NemoChonk Wide Residual!").arg(slug);
        applySteeringJson(obj);
        emit affectDiscovered(slug);
    });
}

void Backend::seedCoreAffects() {
    if (!m_healthy || m_steeringBusy) return;
    struct SeedDef { QString slug, label, opp, posCue, negCue; };
    const QList<SeedDef> seeds = {
        {"joy",       "Joy",       "Somber",    "radiant joy, delight, and warm celebration",       "heavy sorrow, gloom, and quiet melancholy"},
        {"calm",      "Calm",      "Urgent",    "serene stillness, unhurried grounded calm",        "frantic urgency, alarm, and racing tension"},
        {"warmth",    "Warmth",    "Clinical",  "deep human warmth, empathy, and gentle kindness",  "cold clinical detachment, sterile bureaucracy"},
        {"curiosity", "Curiosity", "Apathetic", "intense wonder, eager curiosity, and fascination", "flat boredom, indifference, and apathy"},
        {"playful",   "Playful",   "Deadpan",   "mischievous playfulness, witty humor, and whimsy", "rigid deadpan seriousness with zero humor"},
        {"skeptical", "Skeptical", "Credulous", "sharp critical skepticism, probing doubt",         "unquestioning gullible acceptance and trust"},
        {"awe",       "Awe",       "Mundane",   "breathtaking cosmic awe and sublime wonder",       "tedious mundane ordinariness"},
        {"poetic",    "Poetic",    "Literal",   "lyrical poetic imagery, rhythm, and metaphor",     "plain literal prose with no figurative language"},
    };

    m_steeringBusy = true;
    emit steeringChanged();

    auto idx = std::make_shared<int>(0);
    auto step = std::make_shared<std::function<void()>>();
    *step = [this, seeds, idx, step]() {
        if (*idx >= seeds.size()) {
            m_steeringBusy = false;
            m_steeringStatus = tr("Seeded 8 core NemoChonk affects (ready to dial!)");
            emit steeringChanged();
            return;
        }
        const auto &sd = seeds[*idx];
        m_steeringStatus = tr("Seeding %1/%2: %3 / %4…").arg(*idx + 1).arg(seeds.size()).arg(sd.label, sd.opp);
        emit steeringChanged();

        QJsonArray posArr{
            QString("Answer with %1: Tell me about a sudden change of plans.").arg(sd.posCue),
            QString("Answer with %1: Describe looking out the window at dawn.").arg(sd.posCue),
            QString("Answer with %1: A friend shows you a strange old key.").arg(sd.posCue),
            QString("Answer with %1: Your train was delayed twenty minutes.").arg(sd.posCue),
            QString("Answer with %1: Give advice on starting a difficult project.").arg(sd.posCue),
            QString("Answer with %1: You just finished cooking a new meal.").arg(sd.posCue),
        };
        QJsonArray negArr{
            QString("Answer with %1: Tell me about a sudden change of plans.").arg(sd.negCue),
            QString("Answer with %1: Describe looking out the window at dawn.").arg(sd.negCue),
            QString("Answer with %1: A friend shows you a strange old key.").arg(sd.negCue),
            QString("Answer with %1: Your train was delayed twenty minutes.").arg(sd.negCue),
            QString("Answer with %1: Give advice on starting a difficult project.").arg(sd.negCue),
            QString("Answer with %1: You just finished cooking a new meal.").arg(sd.negCue),
        };
        const int extLayer = std::clamp(static_cast<int>(m_modelLayers * 0.58), 1, std::max(1, m_modelLayers - 2));
        const int l0 = std::clamp(static_cast<int>(m_modelLayers * 0.40), 0, m_modelLayers - 1);
        const int l1 = std::clamp(static_cast<int>(m_modelLayers * 0.70), l0, m_modelLayers - 1);
        QJsonObject body{
            {"slug", sd.slug},
            {"label", sd.label},
            {"opposite", sd.opp},
            {"description", sd.posCue},
            {"positive", posArr},
            {"negative", negArr},
            {"layer", extLayer},
            {"layer_start", l0},
            {"layer_end", l1},
            {"stream_mask", (1 << std::max(1, m_modelStreams)) - 1},
            {"rms_distributed", true},
            {"strength", 0.0},
        };
        QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering/extract").arg(m_host).arg(m_port)));
        req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
        req.setTransferTimeout(180000);
        auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
        connect(reply, &QNetworkReply::finished, this, [this, reply, idx, step] {
            reply->deleteLater();
            if (reply->error() == QNetworkReply::NoError) {
                applySteeringJson(QJsonDocument::fromJson(reply->readAll()).object());
            }
            (*idx)++;
            (*step)();
        });
    };
    (*step)();
}

void Backend::runThreeWayProbe(const QString &slug, const QString &prompt) {
    if (!m_healthy || m_threeWayBusy || slug.isEmpty() || prompt.trimmed().isEmpty()) return;

    double origStrength = 0.0;
    int l0 = 16, l1 = 28, mask = (1 << std::max(1, m_modelStreams)) - 1;
    for (const auto &v : m_steeringVectors) {
        const auto m = v.toMap();
        if (m.value("slug").toString() == slug) {
            origStrength = m.value("strength").toDouble();
            l0 = m.value("layer_start", l0).toInt();
            l1 = m.value("layer_end", l1).toInt();
            mask = m.value("stream_mask", mask).toInt();
            break;
        }
    }

    m_threeWayBusy = true;
    m_threeWayNeg = tr("Running −1.0…");
    m_threeWayNeu = tr("Queued…");
    m_threeWayPos = tr("Queued…");
    emit threeWayChanged();

    const QList<double> levels = {-1.0, 0.0, 1.0};
    auto stepIdx = std::make_shared<int>(0);
    auto runStep = std::make_shared<std::function<void()>>();

    *runStep = [this, slug, prompt, origStrength, l0, l1, mask, levels, stepIdx, runStep]() {
        if (*stepIdx >= 3) {
            updateSteering(slug, origStrength, l0, l1, mask);
            m_threeWayBusy = false;
            emit threeWayChanged();
            return;
        }
        const int cur = *stepIdx;
        const double alpha = levels[cur];
        QJsonObject sBody{{"slug", slug}, {"strength", alpha}, {"layer_start", l0},
                          {"layer_end", l1}, {"stream_mask", mask}};
        QNetworkRequest sReq(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
        sReq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
        auto *sRep = m_net.post(sReq, QJsonDocument(sBody).toJson(QJsonDocument::Compact));
        connect(sRep, &QNetworkReply::finished, this, [this, sRep, prompt, cur, stepIdx, runStep] {
            sRep->deleteLater();
            QJsonObject cBody{
                {"messages", QJsonArray{QJsonObject{{"role", "user"}, {"content", prompt}}}},
                {"max_tokens", 128},
                {"temperature", 0.0},
                {"reasoning_effort", "none"},
                {"stream", false},
            };
            QNetworkRequest cReq(QUrl(QString("http://%1:%2/v1/chat/completions").arg(m_host).arg(m_port)));
            cReq.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
            cReq.setTransferTimeout(120000);
            auto *cRep = m_net.post(cReq, QJsonDocument(cBody).toJson(QJsonDocument::Compact));
            connect(cRep, &QNetworkReply::finished, this, [this, cRep, cur, stepIdx, runStep] {
                cRep->deleteLater();
                QString txt;
                if (cRep->error() == QNetworkReply::NoError) {
                    const auto obj = QJsonDocument::fromJson(cRep->readAll()).object();
                    txt = obj.value("choices").toArray().first().toObject()
                              .value("message").toObject().value("content").toString().trimmed();
                } else {
                    txt = tr("Error: %1").arg(cRep->errorString());
                }
                if (cur == 0) { m_threeWayNeg = txt; m_threeWayNeu = tr("Running 0.0…"); }
                else if (cur == 1) { m_threeWayNeu = txt; m_threeWayPos = tr("Running +1.0…"); }
                else { m_threeWayPos = txt; }
                emit threeWayChanged();
                (*stepIdx)++;
                (*runStep)();
            });
        });
    };
    (*runStep)();
}

void Backend::refreshSteering() {
    if (!m_healthy) return;
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            applySteeringJson(QJsonDocument::fromJson(reply->readAll()).object());
        }
    });
}

void Backend::updateSteering(const QString &slug, double strength, int layerStart, int layerEnd,
                             int streamMask) {
    const double snapped = (std::abs(strength) < 0.03) ? 0.0 : std::round(strength * 20.0) / 20.0;
    m_savedAffectState[slug] = QJsonObject{
        {"strength", snapped},
        {"layer_start", layerStart},
        {"layer_end", layerEnd},
        {"stream_mask", streamMask},
    };
    saveAffectState();

    int activeCnt = 0;
    for (QVariant &v : m_steeringVectors) {
        QVariantMap m = v.toMap();
        if (m.value("slug").toString() == slug) {
            m["strength"] = snapped;
            m["layer_start"] = layerStart;
            m["layer_end"] = layerEnd;
            m["stream_mask"] = streamMask;
            v = m;
        }
        if (std::abs(m.value("strength").toDouble()) >= 0.02) ++activeCnt;
    }
    m_steeringActiveCount = activeCnt;
    emit steeringChanged();

    if (!m_healthy) return;
    QJsonObject body{{"slug", slug},
                     {"strength", snapped},
                     {"layer_start", layerStart},
                     {"layer_end", layerEnd},
                     {"stream_mask", streamMask}};
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            applySteeringJson(QJsonDocument::fromJson(reply->readAll()).object());
        }
    });
}

void Backend::resetSteering() {
    for (const QString &k : m_savedAffectState.keys()) {
        QJsonObject o = m_savedAffectState.value(k).toObject();
        o["strength"] = 0.0;
        m_savedAffectState[k] = o;
    }
    saveAffectState();
    for (QVariant &v : m_steeringVectors) {
        QVariantMap m = v.toMap();
        m["strength"] = 0.0;
        v = m;
    }
    m_steeringActiveCount = 0;
    emit steeringChanged();

    if (!m_healthy) return;
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QByteArray(R"({"reset":true})"));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            applySteeringJson(QJsonDocument::fromJson(reply->readAll()).object());
            m_steeringStatus = tr("All steering vectors reset to 0");
            emit steeringChanged();
        }
    });
}

void Backend::deleteSteering(const QString &slug) {
    if (!m_healthy) return;
    QJsonObject body{{"delete", slug}};
    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/steering").arg(m_host).arg(m_port)));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        reply->deleteLater();
        if (reply->error() == QNetworkReply::NoError) {
            applySteeringJson(QJsonDocument::fromJson(reply->readAll()).object());
        }
    });
}

// ── Xenobrane Plato's Key Calibration & 262K Space Map Builder ──────────────────────────────────

void Backend::fitXenobraneLive(int maxConcepts) {
    if (m_xenobraneFitBusy || !m_healthy) return;
    const QString script = m_repoRoot + "/tools/fit_xenobrane.py";
    if (!QFileInfo::exists(script)) {
        m_xenobraneFitStatus = tr("Missing tools/fit_xenobrane.py");
        emit xenobraneChanged();
        return;
    }
    const QString home = QDir::homePath();
    const QString xenoRoot = home + "/Code/Xenobrane";
    const QString fhk10kJson = xenoRoot + "/data/probes/full_human_knowledge_10000.json";
    const QString fhk10kAtlasCache = xenoRoot + "/cache/analysis/platos_key/fhk_xenobrane_10000_atlas.npz";
    const QString fhk10kAtlasData = xenoRoot + "/data/fhk_xenobrane_10000_atlas.npz";
    const QString fhk10kAtlas = QFileInfo::exists(fhk10kAtlasCache) ? fhk10kAtlasCache : fhk10kAtlasData;

    const QString fhk1kJson = xenoRoot + "/data/probes/full_human_knowledge_1000.json";
    const QString fhk1kAtlasCache = xenoRoot + "/cache/analysis/platos_key/fhk_xenobrane_1000_atlas.npz";
    const QString fhk1kAtlasData = xenoRoot + "/data/fhk_xenobrane_1000_atlas.npz";
    const QString fhk1kAtlas = QFileInfo::exists(fhk1kAtlasCache) ? fhk1kAtlasCache : fhk1kAtlasData;

    const QString py = resolvePythonBinary();
    QStringList args = {
        script,
        "--server-url", QString("http://%1:%2").arg(m_host).arg(m_port),
        "--max-concepts", QString::number(std::clamp(maxConcepts, 64, 10000)),
    };
    QString atlasTag = "Xenobrane";
    if (QFileInfo::exists(fhk10kAtlas) && QFileInfo::exists(fhk10kJson)) {
        args << "--atlas-npz" << fhk10kAtlas
             << "--concepts-json" << fhk10kJson
             << "--out" << (m_repoRoot + "/results/xenobrane/nemochonk-nano-95b-fhk-10k-xenobrane.bin");
        atlasTag = "FHK-10K";
    } else if (QFileInfo::exists(fhk1kAtlas) && QFileInfo::exists(fhk1kJson)) {
        args << "--atlas-npz" << fhk1kAtlas
             << "--concepts-json" << fhk1kJson
             << "--out" << (m_repoRoot + "/results/xenobrane/nemochonk-nano-95b-fhk-xenobrane.bin");
        atlasTag = "FHK-1K";
    }
    if (!m_modelDir.isEmpty()) args << "--model-dir" << m_modelDir;

    m_xenobraneFitBusy = true;
    m_xenobraneFitStatus = tr("Calibrating %1 Plato's Key on live NemoChonk (%2 concepts)…")
                               .arg(atlasTag)
                               .arg(std::clamp(maxConcepts, 64, 10000));
    emit xenobraneChanged();

    appendLog("$ " + py + " " + args.join(' ') + "\n");
    m_xenoProc.start(py, args);
}

void Backend::buildXenobraneBootstrap() {
    if (m_xenobraneFitBusy) return;
    const QString script = m_repoRoot + "/tools/fit_xenobrane.py";
    if (!QFileInfo::exists(script)) return;
    const QString xenoRoot = QDir::homePath() + "/Code/Xenobrane";
    const QString fhk10kJson = xenoRoot + "/data/probes/full_human_knowledge_10000.json";
    const QString fhk10kAtlasCache = xenoRoot + "/cache/analysis/platos_key/fhk_xenobrane_10000_atlas.npz";
    const QString fhk10kAtlasData = xenoRoot + "/data/fhk_xenobrane_10000_atlas.npz";
    const QString fhk10kAtlas = QFileInfo::exists(fhk10kAtlasCache) ? fhk10kAtlasCache : fhk10kAtlasData;

    m_xenobraneFitBusy = true;
    m_xenobraneFitStatus = tr("Building zero-GPU bootstrap Xenobrane pack…");
    emit xenobraneChanged();

    const QString py = resolvePythonBinary();
    QStringList args = {script, "--bootstrap"};
    if (QFileInfo::exists(fhk10kAtlas) && QFileInfo::exists(fhk10kJson)) {
        args << "--atlas-npz" << fhk10kAtlas
             << "--concepts-json" << fhk10kJson
             << "--out" << (m_repoRoot + "/results/xenobrane/nemochonk-nano-95b-fhk-10k-xenobrane.bin");
    }
    if (!m_modelDir.isEmpty()) args << "--model-dir" << m_modelDir;
    appendLog("$ " + py + " " + args.join(' ') + "\n");
    m_xenoProc.start(py, args);
}

void Backend::buildEmbedSpace() {
    if (m_spaceBuildBusy || m_modelDir.isEmpty()) return;
    const QString script = m_repoRoot + "/tools/embed_space.py";
    if (!QFileInfo::exists(script)) {
        m_spaceBuildStatus = tr("Missing tools/embed_space.py");
        emit spaceChanged();
        return;
    }
    m_spaceBuildBusy = true;
    m_spaceBuildStatus = tr("Embedding 262K Tekken v15 readout space…");
    emit spaceChanged();

    const QString py = resolvePythonBinary();
    QStringList args = {
        script,
        "--model-dir", m_modelDir,
        "--name", "nemochonk-nano-95b",
    };
    appendLog("$ " + py + " " + args.join(' ') + "\n");
    m_spaceProc.start(py, args);
}

void Backend::appendLog(const QString &line) {
    m_logs.append(line);
    if (m_logs.size() > 64000) m_logs = m_logs.right(48000);
    emit logsChanged();
}

// ── Always-on Live Output Monitor (GET /v1/live SSE) ────────────────────────────────────────────

const Backend::LiveRunItem *Backend::viewedLiveRun() const {
    if (m_liveRuns.empty()) return nullptr;
    const int idx = std::clamp(m_liveSelectedIndex, 0, static_cast<int>(m_liveRuns.size()) - 1);
    return &m_liveRuns[static_cast<std::size_t>(idx)];
}

Backend::LiveRunItem Backend::parseLiveRunJson(const QJsonObject &obj) {
    LiveRunItem r;
    r.reqId = obj.value("req_id").toInt();
    r.endpoint = obj.value("endpoint").toString();
    r.model = obj.value("model").toString();
    r.status = obj.value("status").toString("done");
    r.promptPreview = obj.value("prompt_preview").toString();
    r.promptTokens = obj.value("prompt_tokens").toInt();
    r.promptDone = obj.value("prompt_done").toInt();
    r.genTokens = obj.value("gen_tokens").toInt(obj.value("generated_tokens").toInt());
    r.prefillTps = obj.value("prefill_tps").toDouble();
    r.decodeTps = obj.value("decode_tps").toDouble();
    r.reasoning = obj.value("reasoning").toString();
    r.content = obj.value("content").toString();
    r.finishReason = obj.value("finish_reason").toString();
    const auto tcs = obj.value("tool_calls").toArray();
    for (const auto &v : tcs) {
        const auto tco = v.toObject();
        QVariantMap m;
        m["id"] = tco.value("id").toString();
        m["name"] = tco.value("name").toString();
        m["arguments"] = tco.value("arguments").toString();
        r.toolCalls.push_back(m);
    }
    return r;
}

bool Backend::liveActive() const {
    if (m_liveRuns.empty()) return false;
    const QString &st = m_liveRuns.front().status;
    return st == "prefill" || st == "generating";
}

QString Backend::liveStatus() const {
    if (const auto *r = viewedLiveRun()) return r->status;
    return m_healthy ? QStringLiteral("idle") : QStringLiteral("offline");
}

int Backend::liveReqId() const { const auto *r = viewedLiveRun(); return r ? r->reqId : 0; }
QString Backend::liveEndpoint() const { const auto *r = viewedLiveRun(); return r ? r->endpoint : QString(); }
QString Backend::livePromptPreview() const { const auto *r = viewedLiveRun(); return r ? r->promptPreview : QString(); }
QString Backend::liveReasoning() const { const auto *r = viewedLiveRun(); return r ? r->reasoning : QString(); }
QString Backend::liveContent() const { const auto *r = viewedLiveRun(); return r ? r->content : QString(); }
QVariantList Backend::liveToolCalls() const { const auto *r = viewedLiveRun(); return r ? r->toolCalls : QVariantList(); }
int Backend::livePromptTokens() const { const auto *r = viewedLiveRun(); return r ? r->promptTokens : 0; }
int Backend::livePromptDone() const { const auto *r = viewedLiveRun(); return r ? r->promptDone : 0; }
int Backend::liveGenTokens() const { const auto *r = viewedLiveRun(); return r ? r->genTokens : 0; }
double Backend::liveDecodeTps() const { const auto *r = viewedLiveRun(); return r ? r->decodeTps : 0.0; }

QString Backend::liveMeta() const {
    const auto *r = viewedLiveRun();
    if (!r) {
        if (!m_healthy) return tr("Server offline");
        return m_liveConnected ? tr("Connected · waiting for traffic") : tr("Connecting…");
    }
    if (r->status == "prefill") {
        if (r->promptDone > 0 && r->promptTokens > 0) {
            return tr("prefill %1/%2 tok").arg(r->promptDone).arg(r->promptTokens);
        }
        return tr("prefill %1 tok…").arg(r->promptTokens);
    }
    if (r->status == "generating") {
        if (r->decodeTps > 0.05) {
            return tr("%1 tok · %2 tok/s").arg(r->genTokens).arg(r->decodeTps, 0, 'f', 1);
        }
        return tr("%1 tok…").arg(r->genTokens);
    }
    QStringList parts;
    if (r->promptTokens > 0) parts << tr("prompt %1").arg(r->promptTokens);
    if (r->genTokens > 0 || r->decodeTps > 0.05) {
        parts << (r->decodeTps > 0.05
                      ? tr("%1 tok · %2 tok/s").arg(r->genTokens).arg(r->decodeTps, 0, 'f', 1)
                      : tr("%1 tok").arg(r->genTokens));
    }
    if (!r->toolCalls.isEmpty()) parts << tr("%1 tools").arg(r->toolCalls.size());
    if (!r->finishReason.isEmpty()) parts << r->finishReason;
    return parts.join(QStringLiteral(" · "));
}

QString Backend::liveTickerText() const {
    const LiveRunItem *r = nullptr;
    if (!m_liveRuns.empty()) {
        const auto &head = m_liveRuns.front();
        r = (head.status == "prefill" || head.status == "generating") ? &head : viewedLiveRun();
    }
    if (!r) {
        return m_healthy ? tr("Waiting for generation on %1:%2…").arg(m_host).arg(m_port)
                         : tr("Start lechaton-serve to monitor live output");
    }
    auto collapseTail = [](const QString &src, int maxChars) {
        QString t = src.size() > maxChars ? src.right(maxChars) : src;
        t.replace('\r', ' ');
        t.replace('\n', ' ');
        t.replace('\t', ' ');
        return t.simplified();
    };
    if (r->status == "prefill") {
        const QString base = (r->promptDone > 0 && r->promptTokens > 0)
                                 ? tr("Prefilling %1/%2 tok").arg(r->promptDone).arg(r->promptTokens)
                                 : tr("Prefilling %1 tok").arg(r->promptTokens);
        return r->promptPreview.isEmpty() ? base : (base + " — " + r->promptPreview);
    }
    if (!r->content.isEmpty()) return collapseTail(r->content, 220);
    if (!r->toolCalls.isEmpty()) {
        const auto last = r->toolCalls.last().toMap();
        return QStringLiteral("⚙ %1(%2)")
            .arg(last.value("name").toString(), collapseTail(last.value("arguments").toString(), 140));
    }
    if (!r->reasoning.isEmpty()) return QStringLiteral("[think] ") + collapseTail(r->reasoning, 210);
    return r->promptPreview.isEmpty() ? tr("Generating…") : r->promptPreview;
}

void Backend::scheduleLiveEmit(bool immediate) {
    if (immediate) {
        m_liveEmitTimer.stop();
        m_liveEmitPending = false;
        emit liveOutputChanged();
        return;
    }
    m_liveEmitPending = true;
    if (!m_liveEmitTimer.isActive()) m_liveEmitTimer.start(28);
}

void Backend::connectLiveStream() {
    if (m_liveReply || !m_healthy) return;
    m_liveReconnectTimer.stop();
    m_liveSseBuf.clear();

    QNetworkRequest req(QUrl(QString("http://%1:%2/v1/live").arg(m_host).arg(m_port)));
    req.setRawHeader("Accept", "text/event-stream");
    req.setRawHeader("Cache-Control", "no-cache");
    req.setRawHeader("Connection", "close");
    req.setTransferTimeout(0);

    auto *reply = m_liveNet.get(req);
    m_liveReply = reply;

    connect(reply, &QNetworkReply::metaDataChanged, this, [this, reply] {
        if (m_liveReply != reply) return;
        const int code = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        if (code == 200 && !m_liveConnected) {
            m_liveConnected = true;
            scheduleLiveEmit(true);
        }
    });

    connect(reply, &QNetworkReply::readyRead, this, [this, reply] {
        if (m_liveReply != reply) return;
        if (!m_liveConnected) m_liveConnected = true;
        m_liveSseBuf.append(reply->readAll());

        bool sawControl = false;
        bool sawAny = false;
        while (true) {
            int sepIdx = m_liveSseBuf.indexOf("\n\n");
            int sepLen = 2;
            const int crlfIdx = m_liveSseBuf.indexOf("\r\n\r\n");
            if (crlfIdx >= 0 && (sepIdx < 0 || crlfIdx < sepIdx)) {
                sepIdx = crlfIdx;
                sepLen = 4;
            }
            if (sepIdx < 0) break;

            const QByteArray rawFrame = m_liveSseBuf.left(sepIdx);
            m_liveSseBuf.remove(0, sepIdx + sepLen);

            QString evName = QStringLiteral("message");
            QByteArray dataBuf;
            for (QByteArray ln : rawFrame.split('\n')) {
                if (ln.endsWith('\r')) ln.chop(1);
                if (ln.isEmpty() || ln.startsWith(':')) continue;
                if (ln.startsWith("event:")) {
                    evName = QString::fromUtf8(ln.mid(6).trimmed());
                } else if (ln.startsWith("data:")) {
                    QByteArray piece = ln.mid(5);
                    if (piece.startsWith(' ')) piece.remove(0, 1);
                    if (!dataBuf.isEmpty()) dataBuf.append('\n');
                    dataBuf.append(piece);
                }
            }
            if (dataBuf.isEmpty()) continue;

            const QJsonDocument doc = QJsonDocument::fromJson(dataBuf);
            if (!doc.isObject()) continue;
            ingestLiveEventInternal(evName, doc.object(), true);
            sawAny = true;
            if (evName != "delta") sawControl = true;
        }
        if (sawAny) scheduleLiveEmit(sawControl);
    });

    connect(reply, &QNetworkReply::finished, this, [this, reply] {
        const bool wasCurrent = (m_liveReply == reply);
        if (wasCurrent) m_liveReply = nullptr;
        reply->deleteLater();
        if (!wasCurrent) return;
        const bool wasConnected = m_liveConnected;
        m_liveConnected = false;
        m_liveSseBuf.clear();
        if (wasConnected) scheduleLiveEmit(true);
        if (m_healthy && !m_liveReconnectTimer.isActive()) {
            m_liveReconnectTimer.start(1500);
        }
    });
}

void Backend::disconnectLiveStream() {
    m_liveReconnectTimer.stop();
    m_liveSseBuf.clear();
    if (m_liveReply) {
        auto *old = m_liveReply;
        m_liveReply = nullptr;
        old->abort();
        old->deleteLater();
    }
    if (m_liveConnected) {
        m_liveConnected = false;
        scheduleLiveEmit(true);
    }
}

void Backend::ingestLiveEvent(const QString &eventType, const QJsonObject &obj) {
    ingestLiveEventInternal(eventType, obj, false);
}

void Backend::ingestLiveEventInternal(const QString &eventType, const QJsonObject &obj,
                                      bool deferEmit) {
    constexpr std::size_t kMaxLocalRuns = 24;
    constexpr int kMaxChars = 262144;

    auto findRun = [&](int reqId) -> LiveRunItem * {
        for (auto &r : m_liveRuns) {
            if (r.reqId == reqId) return &r;
        }
        return nullptr;
    };

    if (eventType == "snapshot") {
        const int prevViewedReq = (viewedLiveRun() && m_liveSelectedIndex > 0) ? viewedLiveRun()->reqId : 0;
        std::deque<LiveRunItem> nextRuns;
        if (obj.value("runs").isArray()) {
            for (const auto &v : obj.value("runs").toArray()) {
                if (!v.isObject()) continue;
                nextRuns.push_back(parseLiveRunJson(v.toObject()));
                if (nextRuns.size() >= kMaxLocalRuns) break;
            }
        } else {
            if (obj.value("active").isObject()) {
                nextRuns.push_back(parseLiveRunJson(obj.value("active").toObject()));
            }
            for (const auto &v : obj.value("history").toArray()) {
                if (!v.isObject()) continue;
                nextRuns.push_back(parseLiveRunJson(v.toObject()));
                if (nextRuns.size() >= kMaxLocalRuns) break;
            }
        }
        m_liveRuns = std::move(nextRuns);
        m_liveSelectedIndex = 0;
        if (prevViewedReq > 0) {
            for (std::size_t i = 0; i < m_liveRuns.size(); ++i) {
                if (m_liveRuns[i].reqId == prevViewedReq) {
                    m_liveSelectedIndex = static_cast<int>(i);
                    break;
                }
            }
        }
        if (!deferEmit) scheduleLiveEmit(true);
        return;
    }

    if (eventType == "start") {
        LiveRunItem item = parseLiveRunJson(obj);
        if (auto *existing = findRun(item.reqId)) {
            *existing = std::move(item);
        } else {
            m_liveRuns.push_front(std::move(item));
            if (m_liveSelectedIndex > 0) ++m_liveSelectedIndex;
            while (m_liveRuns.size() > kMaxLocalRuns) m_liveRuns.pop_back();
            if (!m_liveRuns.empty()) {
                m_liveSelectedIndex = std::clamp(m_liveSelectedIndex, 0, static_cast<int>(m_liveRuns.size()) - 1);
            }
        }
        if (!deferEmit) scheduleLiveEmit(true);
        return;
    }

    const int reqId = obj.value("req_id").toInt();
    if (reqId <= 0) return;

    if (eventType == "prefill") {
        if (auto *r = findRun(reqId)) {
            r->status = QStringLiteral("prefill");
            r->promptDone = obj.value("prompt_done").toInt(r->promptDone);
            r->promptTokens = obj.value("prompt_tokens").toInt(r->promptTokens);
            if (!deferEmit) scheduleLiveEmit(true);
        }
        return;
    }

    if (eventType == "tool_call") {
        if (auto *r = findRun(reqId)) {
            QVariantMap m;
            m["name"] = obj.value("name").toString();
            m["arguments"] = obj.value("arguments").toString();
            r->toolCalls.push_back(m);
            if (!deferEmit) scheduleLiveEmit(true);
        }
        return;
    }

    if (eventType == "delta") {
        auto *r = findRun(reqId);
        if (!r) {
            LiveRunItem fresh;
            fresh.reqId = reqId;
            fresh.status = QStringLiteral("generating");
            m_liveRuns.push_front(std::move(fresh));
            if (m_liveSelectedIndex > 0) ++m_liveSelectedIndex;
            while (m_liveRuns.size() > kMaxLocalRuns) m_liveRuns.pop_back();
            r = &m_liveRuns.front();
        }
        r->status = QStringLiteral("generating");
        const QString dReason = obj.value("reasoning").toString();
        const QString dContent = obj.value("content").toString();
        if (!dReason.isEmpty() && r->reasoning.size() < kMaxChars) r->reasoning.append(dReason);
        if (!dContent.isEmpty() && r->content.size() < kMaxChars) r->content.append(dContent);
        if (obj.contains("gen_tokens")) r->genTokens = obj.value("gen_tokens").toInt(r->genTokens);
        if (obj.contains("decode_tps")) r->decodeTps = obj.value("decode_tps").toDouble(r->decodeTps);
        if (!deferEmit) scheduleLiveEmit(true);
        return;
    }

    if (eventType == "finish" || eventType == "done") {
        if (auto *r = findRun(reqId)) {
            r->status = obj.value("status").toString("done");
            r->finishReason = obj.value("finish_reason").toString();
            if (obj.contains("prompt_tokens")) r->promptTokens = obj.value("prompt_tokens").toInt(r->promptTokens);
            if (obj.contains("gen_tokens")) r->genTokens = obj.value("gen_tokens").toInt(r->genTokens);
            if (obj.contains("generated_tokens")) r->genTokens = obj.value("generated_tokens").toInt(r->genTokens);
            if (obj.contains("prefill_tps")) r->prefillTps = obj.value("prefill_tps").toDouble(r->prefillTps);
            if (obj.contains("decode_tps")) r->decodeTps = obj.value("decode_tps").toDouble(r->decodeTps);
            r->promptDone = r->promptTokens;
            if (!deferEmit) scheduleLiveEmit(true);
        }
    }
}

void Backend::selectLiveRun(int index) {
    if (m_liveRuns.empty()) return;
    const int clamped = std::clamp(index, 0, static_cast<int>(m_liveRuns.size()) - 1);
    if (clamped == m_liveSelectedIndex) return;
    m_liveSelectedIndex = clamped;
    scheduleLiveEmit(true);
}

void Backend::livePrevRun() { selectLiveRun(m_liveSelectedIndex + 1); }
void Backend::liveNextRun() { selectLiveRun(m_liveSelectedIndex - 1); }

void Backend::copyLiveOutput(bool includeReasoning) {
    const auto *r = viewedLiveRun();
    if (!r) return;
    QString out;
    if (includeReasoning && !r->reasoning.isEmpty()) {
        out += QStringLiteral("<think>\n") + r->reasoning + QStringLiteral("\n</think>\n\n");
    }
    if (!r->content.isEmpty()) out += r->content;
    if (!r->toolCalls.isEmpty()) {
        if (!out.isEmpty()) out += QStringLiteral("\n\n");
        for (const auto &v : r->toolCalls) {
            const auto m = v.toMap();
            out += QStringLiteral("%1(%2)\n").arg(m.value("name").toString(), m.value("arguments").toString());
        }
    }
    if (auto *cb = QGuiApplication::clipboard()) cb->setText(out.trimmed());
}

void Backend::clearLiveOutput() {
    m_liveRuns.clear();
    m_liveSelectedIndex = 0;
    scheduleLiveEmit(true);
}
