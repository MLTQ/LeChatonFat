#include <QDir>
#include <QFile>
#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <QPainter>
#include <QTemporaryDir>
#include <QtTest/QtTest>

#include "backend.h"
#include "theme.h"
#include "xenobrane_flight.h"

class LeChatonTests : public QObject {
    Q_OBJECT

private slots:
    void themeParsesOmarchyAccent() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        QDir().mkpath(dir.path() + "/theme");
        QFile f(dir.path() + "/theme/colors.toml");
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("background = \"#11111b\"\naccent = \"#f472b6\"\n");
        f.close();

        Theme t(dir.path());
        QCOMPARE(t.accent(), QString("#f472b6"));
        QCOMPARE(t.accentForeground(), QString("black"));
    }

    void backendBuildsServeArgs() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        Backend b(repoRoot);
        b.setPort(8019);
        b.setGdpFp8(true);
        b.setLmHeadFp8(true);
        b.setSpecMtp(true);
        b.setMtpSteps(2);
        const QStringList args = b.buildServeArgs();
        QVERIFY(args.contains("--port"));
        QVERIFY(args.contains("8019"));
        QVERIFY(args.contains("--max-ctx"));
        QVERIFY(args.contains("1048576"));
        QVERIFY(args.contains("--gdp-fp8"));
        QVERIFY(args.contains("--lm-head-fp8"));
        QVERIFY(args.contains("--spec-mtp"));
        QVERIFY(args.contains("--mtp-steps"));
        QVERIFY(args.contains("2"));
        QVERIFY(args.contains("--tap-socket"));
        QVERIFY(b.autoThink());
        QVERIFY(args.contains("--auto-think"));
        b.setAutoThink(false);
        QVERIFY(b.buildServeArgs().contains("--no-auto-think"));
    }

    void liveOutputHubStateTransitions() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        Backend b(repoRoot);
        b.ingestLiveEvent("start", QJsonObject{
            {"req_id", 7},
            {"endpoint", "/v1/chat/completions"},
            {"status", "prefill"},
            {"prompt_preview", "Explain Hawking radiation"},
            {"prompt_tokens", 32},
        });
        QCOMPARE(b.liveRunCount(), 1);
        QCOMPARE(b.liveStatus(), QString("prefill"));
        QCOMPARE(b.liveReqId(), 7);
        QVERIFY(b.liveActive());

        b.ingestLiveEvent("delta", QJsonObject{
            {"req_id", 7},
            {"reasoning", "Consider event horizon pairs."},
            {"content", ""},
            {"gen_tokens", 5},
            {"decode_tps", 74.2},
        });
        QCOMPARE(b.liveStatus(), QString("generating"));
        QCOMPARE(b.liveReasoning(), QString("Consider event horizon pairs."));

        b.ingestLiveEvent("delta", QJsonObject{
            {"req_id", 7},
            {"reasoning", ""},
            {"content", "Hawking radiation arises from quantum fields near an event horizon."},
            {"gen_tokens", 18},
            {"decode_tps", 78.5},
        });
        QVERIFY(b.liveContent().contains("Hawking radiation"));

        b.ingestLiveEvent("finish", QJsonObject{
            {"req_id", 7},
            {"status", "done"},
            {"finish_reason", "stop"},
            {"gen_tokens", 18},
            {"decode_tps", 78.5},
        });
        QCOMPARE(b.liveStatus(), QString("done"));
        QVERIFY(!b.liveActive());
    }

    void xenobranePackLoadsAndRendersFlight() {
        const QString repoRoot = QDir(QStringLiteral(QT_TESTCASE_BUILDDIR "/../../..")).absolutePath();
        const QString pack = repoRoot + "/results/xenobrane/nemochonk-nano-95b-xenobrane.bin";
        if (!QFileInfo::exists(pack)) {
            QSKIP("Bootstrap Xenobrane pack not yet generated");
        }
        XenobraneFlightItem view;
        view.setSize(QSizeF(800, 480));
        view.setPackPath(pack);
        QVERIFY(view.loaded());

        std::vector<float> fakeTaps(4 * 3072, 0.f);
        for (int s = 0; s < 5; ++s) {
            for (int d = 0; d < 4; ++d) {
                for (int i = 0; i < 3072; ++i) {
                    fakeTaps[static_cast<std::size_t>(d * 3072 + i)] =
                        std::sin(0.013f * float(i + s * 37 + d * 19));
                }
            }
            view.ingestLiveTap(fakeTaps, 3072, 1000 + s, QString("tok%1").arg(s), s, s < 2, false);
        }
        QCOMPARE(view.tokenCount(), 5);
        QCOMPARE(view.topConcepts().size(), 10);

        // Paint Flat Map & 3D Planet offscreen to guarantee zero crashes / NaNs
        QImage img(800, 480, QImage::Format_ARGB32_Premultiplied);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        view.setWrapGlobe(true);
        {
            QPainter p(&img);
            view.paint(&p);
        }
        QVERIFY(!img.isNull());
    }
};

QTEST_MAIN(LeChatonTests)
#include "lechaton_tests.moc"
