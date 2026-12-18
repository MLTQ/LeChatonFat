#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QUrl>
#include <QtQml>

#include "backend.h"
#include "space_viewer.h"
#include "tap_scope.h"
#include "theme.h"
#include "xenobrane_flight.h"

int main(int argc, char *argv[]) {
    QGuiApplication app(argc, argv);
    app.setApplicationName("LeChatonFat");
    app.setOrganizationName("LeChatonFat");
    app.setDesktopFileName("lechaton");

    QQuickStyle::setStyle("Material");

    qmlRegisterType<TapScopeItem>("LeChaton", 1, 0, "TapScope");
    qmlRegisterType<SpaceViewerItem>("LeChaton", 1, 0, "SpaceViewerItem");
    qmlRegisterType<XenobraneFlightItem>("LeChaton", 1, 0, "XenobraneFlight");

    Theme theme;
    Backend backend;

    QQmlApplicationEngine engine;
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);

    const QUrl url(QStringLiteral("qrc:/Main.qml"));
    QObject::connect(
        &engine, &QQmlApplicationEngine::objectCreationFailed, &app,
        []() { QCoreApplication::exit(-1); }, Qt::QueuedConnection);
    engine.load(url);

    return app.exec();
}
