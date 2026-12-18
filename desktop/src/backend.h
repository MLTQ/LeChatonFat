#pragma once

#include <QJsonObject>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QObject>
#include <QProcess>
#include <QStringList>
#include <QTimer>
#include <QVariantList>

#include <deque>

class Backend : public QObject {
    Q_OBJECT
    Q_PROPERTY(QString repoRoot READ repoRoot CONSTANT)
    Q_PROPERTY(QString serveBinary READ serveBinary NOTIFY configChanged)
    Q_PROPERTY(QString tapSocket READ tapSocket CONSTANT)
    Q_PROPERTY(QString vocabPath READ vocabPath NOTIFY configChanged)

    Q_PROPERTY(QStringList models READ models NOTIFY discoveryChanged)
    Q_PROPERTY(QStringList spacePacks READ spacePacks NOTIFY discoveryChanged)
    Q_PROPERTY(QStringList xenobranePacks READ xenobranePacks NOTIFY discoveryChanged)

    Q_PROPERTY(QString spacePath READ spacePath WRITE setSpacePath NOTIFY spaceChanged)
    Q_PROPERTY(QString tapLensPath READ tapLensPath NOTIFY spaceChanged)
    Q_PROPERTY(bool spaceBuildBusy READ spaceBuildBusy NOTIFY spaceChanged)
    Q_PROPERTY(QString spaceBuildStatus READ spaceBuildStatus NOTIFY spaceChanged)

    Q_PROPERTY(QString xenobranePath READ xenobranePath WRITE setXenobranePath NOTIFY xenobraneChanged)
    Q_PROPERTY(bool xenobraneFitBusy READ xenobraneFitBusy NOTIFY xenobraneChanged)
    Q_PROPERTY(QString xenobraneFitStatus READ xenobraneFitStatus NOTIFY xenobraneChanged)

    Q_PROPERTY(QString modelDir READ modelDir WRITE setModelDir NOTIFY configChanged)
    Q_PROPERTY(QString host READ host WRITE setHost NOTIFY configChanged)
    Q_PROPERTY(int port READ port WRITE setPort NOTIFY configChanged)
    Q_PROPERTY(int maxCtx READ maxCtx WRITE setMaxCtx NOTIFY configChanged)
    Q_PROPERTY(bool spineFp8 READ spineFp8 WRITE setSpineFp8 NOTIFY configChanged)
    Q_PROPERTY(bool gdpFp8 READ gdpFp8 WRITE setGdpFp8 NOTIFY configChanged)
    Q_PROPERTY(bool lmHeadFp8 READ lmHeadFp8 WRITE setLmHeadFp8 NOTIFY configChanged)
    Q_PROPERTY(bool specMtp READ specMtp WRITE setSpecMtp NOTIFY configChanged)
    Q_PROPERTY(int mtpSteps READ mtpSteps WRITE setMtpSteps NOTIFY configChanged)
    Q_PROPERTY(int l2Gb READ l2Gb WRITE setL2Gb NOTIFY configChanged)
    Q_PROPERTY(double stickyBias READ stickyBias WRITE setStickyBias NOTIFY configChanged)
    Q_PROPERTY(bool startUnloaded READ startUnloaded WRITE setStartUnloaded NOTIFY configChanged)
    Q_PROPERTY(bool autoLoad READ autoLoad WRITE setAutoLoad NOTIFY configChanged)
    Q_PROPERTY(QString reasoningEffort READ reasoningEffort WRITE setReasoningEffort NOTIFY configChanged)
    Q_PROPERTY(bool autoThink READ autoThink WRITE setAutoThink NOTIFY configChanged)

    Q_PROPERTY(QString inspectSummary READ inspectSummary NOTIFY inspectChanged)
    Q_PROPERTY(QString cliPreview READ cliPreview NOTIFY configChanged)
    Q_PROPERTY(bool running READ running NOTIFY serverChanged)
    Q_PROPERTY(bool healthy READ healthy NOTIFY serverChanged)
    Q_PROPERTY(bool modelLoaded READ modelLoaded NOTIFY serverChanged)
    Q_PROPERTY(QString modelState READ modelState NOTIFY serverChanged)
    Q_PROPERTY(bool modelBusy READ modelBusy NOTIFY serverChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY serverChanged)
    Q_PROPERTY(QString logs READ logs NOTIFY logsChanged)
    Q_PROPERTY(QVariantList gpus READ gpus NOTIFY gpusChanged)
    Q_PROPERTY(int l1Slots READ l1Slots NOTIFY serverChanged)
    Q_PROPERTY(int l2Slots READ l2Slots NOTIFY serverChanged)

    Q_PROPERTY(bool probeBusy READ probeBusy NOTIFY probeChanged)
    Q_PROPERTY(QVariantList chatMessages READ chatMessages NOTIFY probeChanged)
    Q_PROPERTY(QString probeReply READ probeReply NOTIFY probeChanged)
    Q_PROPERTY(QString probeReasoning READ probeReasoning NOTIFY probeChanged)
    Q_PROPERTY(QString probeMeta READ probeMeta NOTIFY probeChanged)

    // Affect Lab (40-block / 3-Stream Wide Residual Steering)
    Q_PROPERTY(int modelLayers READ modelLayers NOTIFY steeringChanged)
    Q_PROPERTY(int modelStreams READ modelStreams NOTIFY steeringChanged)
    Q_PROPERTY(QVariantList steeringVectors READ steeringVectors NOTIFY steeringChanged)
    Q_PROPERTY(int steeringActiveCount READ steeringActiveCount NOTIFY steeringChanged)
    Q_PROPERTY(double steeringApplyMs READ steeringApplyMs NOTIFY steeringChanged)
    Q_PROPERTY(bool steeringBusy READ steeringBusy NOTIFY steeringChanged)
    Q_PROPERTY(QString steeringStatus READ steeringStatus NOTIFY steeringChanged)
    Q_PROPERTY(bool threeWayBusy READ threeWayBusy NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayNeg READ threeWayNeg NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayNeu READ threeWayNeu NOTIFY threeWayChanged)
    Q_PROPERTY(QString threeWayPos READ threeWayPos NOTIFY threeWayChanged)

    // Always-On Live Output Monitor (GET /v1/live SSE)
    Q_PROPERTY(bool liveConnected READ liveConnected NOTIFY liveOutputChanged)
    Q_PROPERTY(bool liveActive READ liveActive NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveStatus READ liveStatus NOTIFY liveOutputChanged)
    Q_PROPERTY(int liveReqId READ liveReqId NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveEndpoint READ liveEndpoint NOTIFY liveOutputChanged)
    Q_PROPERTY(QString livePromptPreview READ livePromptPreview NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveReasoning READ liveReasoning NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveContent READ liveContent NOTIFY liveOutputChanged)
    Q_PROPERTY(QVariantList liveToolCalls READ liveToolCalls NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveMeta READ liveMeta NOTIFY liveOutputChanged)
    Q_PROPERTY(QString liveTickerText READ liveTickerText NOTIFY liveOutputChanged)
    Q_PROPERTY(int livePromptTokens READ livePromptTokens NOTIFY liveOutputChanged)
    Q_PROPERTY(int livePromptDone READ livePromptDone NOTIFY liveOutputChanged)
    Q_PROPERTY(int liveGenTokens READ liveGenTokens NOTIFY liveOutputChanged)
    Q_PROPERTY(double liveDecodeTps READ liveDecodeTps NOTIFY liveOutputChanged)
    Q_PROPERTY(int liveRunCount READ liveRunCount NOTIFY liveOutputChanged)
    Q_PROPERTY(int liveSelectedIndex READ liveSelectedIndex NOTIFY liveOutputChanged)
    Q_PROPERTY(bool livePinnedLatest READ livePinnedLatest NOTIFY liveOutputChanged)

public:
    explicit Backend(const QString &repoRootOverride = {}, QObject *parent = nullptr);
    ~Backend() override;

    QString repoRoot() const { return m_repoRoot; }
    QString serveBinary() const { return m_serveBinary; }
    QString tapSocket() const { return m_tapSocket; }
    QString vocabPath() const;

    QStringList models() const { return m_models; }
    QStringList spacePacks() const { return m_spacePacks; }
    QStringList xenobranePacks() const { return m_xenobranePacks; }

    QString spacePath() const { return m_spacePath; }
    QString tapLensPath() const { return m_tapLensPath; }
    bool spaceBuildBusy() const { return m_spaceBuildBusy; }
    QString spaceBuildStatus() const { return m_spaceBuildStatus; }

    QString xenobranePath() const { return m_xenobranePath; }
    bool xenobraneFitBusy() const { return m_xenobraneFitBusy; }
    QString xenobraneFitStatus() const { return m_xenobraneFitStatus; }

    QString modelDir() const { return m_modelDir; }
    QString host() const { return m_host; }
    int port() const { return m_port; }
    int maxCtx() const { return m_maxCtx; }
    bool spineFp8() const { return m_spineFp8; }
    bool gdpFp8() const { return m_gdpFp8; }
    bool lmHeadFp8() const { return m_lmHeadFp8; }
    bool specMtp() const { return m_specMtp; }
    int mtpSteps() const { return m_mtpSteps; }
    int l2Gb() const { return m_l2Gb; }
    double stickyBias() const { return m_stickyBias; }
    bool startUnloaded() const { return m_startUnloaded; }
    bool autoLoad() const { return m_autoLoad; }
    QString reasoningEffort() const { return m_reasoningEffort; }
    bool autoThink() const { return m_autoThink; }

    QString inspectSummary() const { return m_inspectSummary; }
    QString cliPreview() const;
    bool running() const;
    bool healthy() const { return m_healthy; }
    bool modelLoaded() const { return m_modelLoaded; }
    QString modelState() const { return m_modelState; }
    bool modelBusy() const {
        return m_modelOpInFlight || m_modelState == "loading" || m_modelState == "unloading";
    }
    QString statusText() const { return m_statusText; }
    QString logs() const { return m_logs; }
    QVariantList gpus() const { return m_gpus; }
    int l1Slots() const { return m_l1Slots; }
    int l2Slots() const { return m_l2Slots; }

    bool probeBusy() const { return m_probeBusy; }
    QVariantList chatMessages() const { return m_chatMessages; }
    QString probeReply() const { return m_probeReply; }
    QString probeReasoning() const { return m_probeReasoning; }
    QString probeMeta() const { return m_probeMeta; }

    int modelLayers() const { return m_modelLayers; }
    int modelStreams() const { return m_modelStreams; }
    QVariantList steeringVectors() const { return m_steeringVectors; }
    int steeringActiveCount() const { return m_steeringActiveCount; }
    double steeringApplyMs() const { return m_steeringApplyMs; }
    bool steeringBusy() const { return m_steeringBusy; }
    QString steeringStatus() const { return m_steeringStatus; }
    bool threeWayBusy() const { return m_threeWayBusy; }
    QString threeWayNeg() const { return m_threeWayNeg; }
    QString threeWayNeu() const { return m_threeWayNeu; }
    QString threeWayPos() const { return m_threeWayPos; }

    bool liveConnected() const { return m_liveConnected; }
    bool liveActive() const;
    QString liveStatus() const;
    int liveReqId() const;
    QString liveEndpoint() const;
    QString livePromptPreview() const;
    QString liveReasoning() const;
    QString liveContent() const;
    QVariantList liveToolCalls() const;
    QString liveMeta() const;
    QString liveTickerText() const;
    int livePromptTokens() const;
    int livePromptDone() const;
    int liveGenTokens() const;
    double liveDecodeTps() const;
    int liveRunCount() const { return static_cast<int>(m_liveRuns.size()); }
    int liveSelectedIndex() const { return m_liveSelectedIndex; }
    bool livePinnedLatest() const { return m_liveSelectedIndex == 0; }

    void setSpacePath(const QString &v);
    void setXenobranePath(const QString &v);
    void setModelDir(const QString &v);
    void setHost(const QString &v);
    void setPort(int v);
    void setMaxCtx(int v);
    void setSpineFp8(bool v);
    void setGdpFp8(bool v);
    void setLmHeadFp8(bool v);
    void setSpecMtp(bool v);
    void setMtpSteps(int v);
    void setL2Gb(int v);
    void setStickyBias(double v);
    void setStartUnloaded(bool v);
    void setAutoLoad(bool v);
    void setReasoningEffort(const QString &v);
    void setAutoThink(bool v);

    QStringList buildServeArgs() const;
    QString resolvePythonBinary() const;

    Q_INVOKABLE void discoverModels();
    Q_INVOKABLE void toggleServer();
    Q_INVOKABLE void startServer();
    Q_INVOKABLE void stopServer();
    Q_INVOKABLE void restartServer();
    Q_INVOKABLE void loadModel();
    Q_INVOKABLE void unloadModel(bool force = false);
    Q_INVOKABLE void toggleModelLoaded();
    Q_INVOKABLE void clearLogs();
    Q_INVOKABLE void copyCli();

    Q_INVOKABLE void sendProbe(const QString &prompt, const QString &effortOverride = {});
    Q_INVOKABLE void stopChat();
    Q_INVOKABLE void clearChat();

    // Affect Lab
    Q_INVOKABLE void refreshSteering();
    Q_INVOKABLE void updateSteering(const QString &slug, double strength, int layerStart,
                                    int layerEnd, int streamMask);
    Q_INVOKABLE void resetSteering();
    Q_INVOKABLE void deleteSteering(const QString &slug);
    Q_INVOKABLE void discoverAffect(const QString &label, const QString &cue);
    Q_INVOKABLE void seedCoreAffects();
    Q_INVOKABLE void clearSteeringStatus();
    Q_INVOKABLE void runThreeWayProbe(const QString &slug, const QString &prompt);

    // Xenobrane & Space Map builders
    Q_INVOKABLE void fitXenobraneLive(int maxConcepts = 250);
    Q_INVOKABLE void buildXenobraneBootstrap();
    Q_INVOKABLE void buildEmbedSpace();

    // Live Output Monitor
    Q_INVOKABLE void selectLiveRun(int index);
    Q_INVOKABLE void livePrevRun();
    Q_INVOKABLE void liveNextRun();
    Q_INVOKABLE void copyLiveOutput(bool includeReasoning = true);
    Q_INVOKABLE void clearLiveOutput();
    Q_INVOKABLE void ingestLiveEvent(const QString &eventType, const QJsonObject &obj);

signals:
    void discoveryChanged();
    void spaceChanged();
    void xenobraneChanged();
    void xenobranePackRebuilt();
    void configChanged();
    void inspectChanged();
    void serverChanged();
    void logsChanged();
    void gpusChanged();
    void probeChanged();
    void steeringChanged();
    void affectDiscovered(const QString &slug);
    void threeWayChanged();
    void liveOutputChanged();

private:
    struct LiveRunItem {
        int reqId = 0;
        QString endpoint;
        QString model;
        QString status;
        QString promptPreview;
        int promptTokens = 0;
        int promptDone = 0;
        int genTokens = 0;
        double prefillTps = 0.0;
        double decodeTps = 0.0;
        QString reasoning;
        QString content;
        QVariantList toolCalls;
        QString finishReason;
    };

    void resolveBinaries();
    void resolveTapLensForSpace();
    void updateInspectSummary();
    void pollGpus();
    void pollHealth();
    void appendLog(const QString &line);
    void applySteeringJson(const QJsonObject &obj);
    void loadSavedAffectState();
    void saveAffectState() const;
    void loadLocalSteeringVectors();
    void syncSavedAffectsToServer();
    void pushLiveAutoThink();
    void syncAutoThinkFromServer();

    void connectLiveStream();
    void disconnectLiveStream();
    void scheduleLiveEmit(bool immediate = false);
    void ingestLiveEventInternal(const QString &eventType, const QJsonObject &obj, bool deferEmit);
    const LiveRunItem *viewedLiveRun() const;
    static LiveRunItem parseLiveRunJson(const QJsonObject &obj);

    QString m_repoRoot;
    QString m_serveBinary;
    QString m_tapSocket = "/tmp/lechaton-taps.sock";

    QStringList m_models;
    QStringList m_spacePacks;
    QStringList m_tapLensPacks;
    QStringList m_xenobranePacks;

    QString m_spacePath;
    QString m_tapLensPath;
    bool m_spaceBuildBusy = false;
    QString m_spaceBuildStatus;

    QString m_xenobranePath;
    bool m_xenobraneFitBusy = false;
    QString m_xenobraneFitStatus;

    QString m_modelDir;
    QString m_host = "127.0.0.1";
    int m_port = 8007;
    int m_maxCtx = 1048576;
    bool m_spineFp8 = true;
    bool m_gdpFp8 = true;
    bool m_lmHeadFp8 = true;
    bool m_specMtp = true;
    int m_mtpSteps = 1;
    int m_l2Gb = 28;
    double m_stickyBias = 0.0;
    bool m_startUnloaded = false;
    bool m_autoLoad = true;
    QString m_reasoningEffort = "high";
    bool m_autoThink = true;

    QString m_inspectSummary;
    QString m_statusText = "Stopped";
    QString m_logs;
    QVariantList m_gpus;
    bool m_healthy = false;
    bool m_modelLoaded = false;
    QString m_modelState = "unloaded";
    bool m_modelOpInFlight = false;
    int m_l1Slots = 0;
    int m_l2Slots = 0;

    bool m_probeBusy = false;
    QVariantList m_chatMessages;
    QString m_probeReply;
    QString m_probeReasoning;
    QString m_probeMeta;
    QNetworkReply *m_activeChatReply = nullptr;

    int m_modelLayers = 40;
    int m_modelStreams = 3;
    QVariantList m_steeringVectors;
    int m_steeringActiveCount = 0;
    double m_steeringApplyMs = -1.0;
    bool m_steeringBusy = false;
    QString m_steeringStatus;
    QJsonObject m_savedAffectState;
    bool m_needSyncSavedAffects = false;

    bool m_threeWayBusy = false;
    QString m_threeWayNeg;
    QString m_threeWayNeu;
    QString m_threeWayPos;

    // Live Output SSE state
    QNetworkAccessManager m_liveNet;
    QNetworkReply *m_liveReply = nullptr;
    QByteArray m_liveSseBuf;
    QTimer m_liveReconnectTimer;
    QTimer m_liveEmitTimer;
    bool m_liveConnected = false;
    bool m_liveEmitPending = false;
    std::deque<LiveRunItem> m_liveRuns;
    int m_liveSelectedIndex = 0;

    QProcess m_server;
    QProcess m_gpuProc;
    QProcess m_spaceProc;
    QProcess m_xenoProc;
    QTimer m_gpuTimer;
    QTimer m_healthTimer;
    QNetworkAccessManager m_net;
};
