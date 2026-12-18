QT += quick quickcontrols2 network gui
CONFIG += c++20

TARGET = lechaton
TEMPLATE = app

INCLUDEPATH += $$PWD/src

HEADERS += \
    $$PWD/src/theme.h \
    $$PWD/src/backend.h \
    $$PWD/src/tap_scope.h \
    $$PWD/src/space_viewer.h \
    $$PWD/src/xenobrane_flight.h

SOURCES += \
    $$PWD/src/main.cpp \
    $$PWD/src/theme.cpp \
    $$PWD/src/backend.cpp \
    $$PWD/src/tap_scope.cpp \
    $$PWD/src/space_viewer.cpp \
    $$PWD/src/xenobrane_flight.cpp

RESOURCES += $$PWD/src/resources.qrc
