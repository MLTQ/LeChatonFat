QT += quick quickcontrols2 network gui testlib
CONFIG += c++20 testcase

TARGET = lechaton_tests
TEMPLATE = app

INCLUDEPATH += $$PWD/../src

HEADERS += \
    $$PWD/../src/theme.h \
    $$PWD/../src/backend.h \
    $$PWD/../src/tap_scope.h \
    $$PWD/../src/space_viewer.h \
    $$PWD/../src/xenobrane_flight.h

SOURCES += \
    $$PWD/lechaton_tests.cpp \
    $$PWD/../src/theme.cpp \
    $$PWD/../src/backend.cpp \
    $$PWD/../src/tap_scope.cpp \
    $$PWD/../src/space_viewer.cpp \
    $$PWD/../src/xenobrane_flight.cpp
