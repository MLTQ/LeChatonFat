import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Always-visible persistent Live Output Drawer docked across all LeChatonFat tabs.
// Streams every generation passing through lechaton-serve (/v1/chat/completions & /v1/messages)
// via Backend's dedicated /v1/live SSE connection, with drag-resizable height and a 1-line live
// ticker when collapsed.
Rectangle {
    id: root

    property color accentColor: "#cf3c4e"
    property color panelBg: "#1a0d11"
    property color cellBg: "#13090c"
    property color borderCol: "#351b22"
    property color textPrimary: "#f5eceb"
    property color textMuted: "#a3828a"
    property int cornerRadius: 5

    property bool expanded: true
    property int expandedHeight: 190
    property int maxExpandedHeight: 460
    property bool showThinking: true
    property bool followOutput: true

    signal copied()

    readonly property int headerHeight: 30
    readonly property bool isGenerating: backend.liveStatus === "generating"
    readonly property bool isPrefill: backend.liveStatus === "prefill"
    readonly property bool isLiveBusy: isGenerating || isPrefill

    readonly property color statusColor: {
        if (isGenerating) return "#4ade80";
        if (isPrefill) return "#e4b267";
        if (backend.liveStatus === "error") return "#f43f5e";
        if (backend.liveStatus === "cancelled") return "#f97316";
        if (backend.liveStatus === "done") return "#e4b267";
        if (backend.liveConnected) return accentColor;
        return "#6b4750";
    }

    readonly property string statusLabel: {
        if (isGenerating) return qsTr("GENERATING");
        if (isPrefill) return qsTr("PREFILL");
        if (backend.liveStatus === "done") return qsTr("DONE");
        if (backend.liveStatus === "cancelled") return qsTr("STOPPED");
        if (backend.liveStatus === "error") return qsTr("ERROR");
        if (backend.liveConnected) return qsTr("IDLE");
        return qsTr("OFFLINE");
    }

    readonly property string shortEndpoint: {
        if (backend.liveEndpoint === "/v1/chat/completions") return "/v1/chat";
        if (backend.liveEndpoint === "/v1/messages") return "/v1/messages";
        return backend.liveEndpoint;
    }

    implicitHeight: expanded ? Math.max(116, Math.min(maxExpandedHeight, expandedHeight)) : headerHeight
    color: "#12090c"
    clip: true

    property bool cursorOn: true
    Timer {
        interval: 480
        repeat: true
        running: root.isGenerating && root.expanded
        onTriggered: root.cursorOn = !root.cursorOn
        onRunningChanged: if (!running) root.cursorOn = true
    }

    function scrollToBottom() {
        if (liveFlick.contentHeight > liveFlick.height) {
            liveFlick.contentY = liveFlick.contentHeight - liveFlick.height;
        } else {
            liveFlick.contentY = 0;
        }
    }

    Connections {
        target: backend
        function onLiveOutputChanged() {
            if (root.expanded && root.followOutput) {
                Qt.callLater(root.scrollToBottom);
            }
        }
    }

    component MiniPill: Rectangle {
        property string text: ""
        property bool active: false
        property bool pillEnabled: true
        property color activeColor: root.accentColor
        property string tip: ""
        signal clicked()

        height: 20
        implicitWidth: pillLbl.implicitWidth + 10
        radius: Math.min(4, root.cornerRadius)
        opacity: pillEnabled ? 1.0 : 0.42
        color: active
            ? Qt.rgba(Qt.color(activeColor).r, Qt.color(activeColor).g, Qt.color(activeColor).b, 0.20)
            : root.cellBg
        border.width: 1
        border.color: active ? activeColor : root.borderCol

        Text {
            id: pillLbl
            anchors.centerIn: parent
            text: parent.text
            font.family: "monospace"
            font.pixelSize: 9
            font.bold: parent.active
            color: parent.active ? root.textPrimary : root.textMuted
        }
        MouseArea {
            id: pMa
            anchors.fill: parent
            hoverEnabled: true
            enabled: parent.pillEnabled
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: parent.clicked()
        }
        ToolTip.visible: pMa.containsMouse && tip.length > 0
        ToolTip.text: tip
    }

    Rectangle {
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: dragMa.containsMouse || dragMa.pressed ? 2 : 1
        color: (dragMa.containsMouse || dragMa.pressed) ? root.accentColor : root.borderCol
        z: 10
    }

    MouseArea {
        id: dragMa
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: 6
        z: 11
        hoverEnabled: true
        preventStealing: true
        cursorShape: Qt.SizeVerCursor
        property real startGlobalY: 0
        property int startHeight: 0
        onPressed: function(mouse) {
            startGlobalY = mapToGlobal(mouse.x, mouse.y).y;
            startHeight = root.expanded ? root.expandedHeight : root.headerHeight;
        }
        onPositionChanged: function(mouse) {
            if (!pressed) return;
            var dy = startGlobalY - mapToGlobal(mouse.x, mouse.y).y;
            var nextH = Math.round(startHeight + dy);
            if (nextH < 72) {
                root.expanded = false;
            } else {
                root.expanded = true;
                root.expandedHeight = Math.max(116, Math.min(root.maxExpandedHeight, nextH));
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: 1
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: root.headerHeight
            color: "#170b0f"

            Rectangle {
                anchors.bottom: parent.bottom
                width: parent.width
                height: 1
                visible: root.expanded
                color: root.borderCol
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 8
                spacing: 7

                RowLayout {
                    spacing: 6

                    Rectangle {
                        width: 7; height: 7; radius: 4
                        color: root.statusColor
                        SequentialAnimation on opacity {
                            loops: Animation.Infinite
                            running: root.isLiveBusy || backend.liveActive
                            NumberAnimation { from: 1.0; to: 0.30; duration: 480 }
                            NumberAnimation { from: 0.30; to: 1.0; duration: 480 }
                        }
                    }

                    Text {
                        text: qsTr("LIVE OUTPUT")
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        font.letterSpacing: 0.6
                        color: root.textPrimary
                    }

                    Rectangle {
                        implicitWidth: stBadgeTxt.implicitWidth + 10
                        implicitHeight: 16
                        radius: Math.min(3, root.cornerRadius)
                        color: Qt.rgba(Qt.color(root.statusColor).r, Qt.color(root.statusColor).g, Qt.color(root.statusColor).b, 0.16)
                        border.width: 1
                        border.color: root.statusColor
                        Text {
                            id: stBadgeTxt
                            anchors.centerIn: parent
                            text: root.statusLabel
                            font.family: "monospace"
                            font.pixelSize: 8
                            font.bold: true
                            color: root.statusColor
                        }
                    }

                    Rectangle {
                        visible: backend.liveReqId > 0
                        implicitWidth: reqTxt.implicitWidth + 10
                        implicitHeight: 16
                        radius: Math.min(3, root.cornerRadius)
                        color: root.cellBg
                        border.width: 1
                        border.color: root.borderCol
                        Text {
                            id: reqTxt
                            anchors.centerIn: parent
                            text: "#" + backend.liveReqId + (root.shortEndpoint.length > 0 ? (" · " + root.shortEndpoint) : "")
                            font.family: "monospace"
                            font.pixelSize: 8
                            color: "#e5cfd2"
                        }
                    }
                }

                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true

                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.left: parent.left
                        anchors.right: parent.right
                        elide: Text.ElideRight
                        font.family: "monospace"
                        font.pixelSize: 10
                        color: root.expanded ? root.textMuted : (backend.liveActive ? "#f5eceb" : root.textMuted)
                        text: root.expanded
                            ? (backend.livePromptPreview.length > 0 ? ("↳ " + backend.livePromptPreview) : "")
                            : backend.liveTickerText
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: root.expanded = !root.expanded
                    }
                }

                Text {
                    visible: backend.liveMeta.length > 0
                    text: backend.liveMeta
                    font.family: "monospace"
                    font.pixelSize: 9
                    font.bold: root.isLiveBusy
                    color: root.isLiveBusy ? root.accentColor : root.textMuted
                }

                RowLayout {
                    visible: backend.liveRunCount > 1
                    spacing: 3

                    MiniPill {
                        text: "‹"
                        pillEnabled: backend.liveSelectedIndex + 1 < backend.liveRunCount
                        tip: qsTr("Older generation")
                        onClicked: backend.livePrevRun()
                    }
                    Text {
                        text: (backend.liveSelectedIndex + 1) + "/" + backend.liveRunCount
                        font.family: "monospace"
                        font.pixelSize: 9
                        color: root.textMuted
                    }
                    MiniPill {
                        text: "›"
                        pillEnabled: backend.liveSelectedIndex > 0
                        tip: qsTr("Newer generation")
                        onClicked: backend.liveNextRun()
                    }
                    MiniPill {
                        visible: !backend.livePinnedLatest
                        text: backend.liveActive ? qsTr("● LIVE") : qsTr("LATEST")
                        active: backend.liveActive
                        activeColor: "#22c55e"
                        tip: qsTr("Jump back to newest live stream")
                        onClicked: {
                            backend.selectLiveRun(0);
                            root.followOutput = true;
                            Qt.callLater(root.scrollToBottom);
                        }
                    }
                }

                MiniPill {
                    visible: root.expanded
                    text: qsTr("THINK")
                    active: root.showThinking
                    activeColor: "#f59e0b"
                    tip: qsTr("Show/hide <think> reasoning stream")
                    onClicked: root.showThinking = !root.showThinking
                }
                MiniPill {
                    visible: root.expanded
                    text: qsTr("FOLLOW")
                    active: root.followOutput
                    tip: qsTr("Auto-scroll to newest tokens")
                    onClicked: {
                        root.followOutput = !root.followOutput;
                        if (root.followOutput) root.scrollToBottom();
                    }
                }
                MiniPill {
                    visible: root.expanded && backend.liveRunCount > 0
                    text: qsTr("COPY")
                    tip: qsTr("Copy current output to clipboard")
                    onClicked: {
                        backend.copyLiveOutput(root.showThinking);
                        root.copied();
                    }
                }
                MiniPill {
                    visible: root.expanded && backend.liveRunCount > 0
                    text: qsTr("CLR")
                    tip: qsTr("Clear recorded live output history")
                    onClicked: backend.clearLiveOutput()
                }
                MiniPill {
                    text: root.expanded ? "▾ O" : "▴ O"
                    active: root.expanded
                    tip: qsTr("Collapse / expand Live Output drawer (O)")
                    onClicked: root.expanded = !root.expanded
                }
            }
        }

        Rectangle {
            visible: root.expanded && root.isPrefill
            Layout.fillWidth: true
            Layout.preferredHeight: 2
            color: "#241117"

            Rectangle {
                height: parent.height
                color: "#e4b267"
                width: backend.livePromptTokens > 0
                    ? Math.max(12, parent.width * Math.min(1.0, backend.livePromptDone / Math.max(1, backend.livePromptTokens)))
                    : parent.width * 0.25
                Behavior on width { NumberAnimation { duration: 120 } }
            }
        }

        Item {
            visible: root.expanded
            Layout.fillWidth: true
            Layout.fillHeight: true

            Flickable {
                id: liveFlick
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                anchors.topMargin: 6
                anchors.bottomMargin: 6
                contentWidth: width
                contentHeight: liveBodyCol.implicitHeight + 10
                boundsBehavior: Flickable.StopAtBounds
                clip: true

                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                onContentHeightChanged: {
                    if (root.followOutput) root.scrollToBottom();
                }

                onContentYChanged: {
                    if (dragging || flicking) {
                        var distFromBottom = (contentHeight - height) - contentY;
                        if (distFromBottom > 28) root.followOutput = false;
                        else if (distFromBottom <= 8) root.followOutput = true;
                    }
                }

                ColumnLayout {
                    id: liveBodyCol
                    width: liveFlick.width - 8
                    spacing: 7

                    Text {
                        visible: backend.liveRunCount === 0
                        Layout.fillWidth: true
                        Layout.topMargin: 18
                        horizontalAlignment: Text.AlignHCenter
                        font.family: "monospace"
                        font.pixelSize: 11
                        color: root.textMuted
                        wrapMode: Text.Wrap
                        text: backend.healthy
                            ? qsTr("Listening on %1:%2/v1/live — every /v1/chat/completions & /v1/messages generation streams here in real time.")
                                  .arg(backend.host).arg(backend.port)
                            : qsTr("Start lechaton-serve (Space) to stream live generations here across all tabs.")
                    }

                    Text {
                        visible: backend.liveRunCount > 0 && root.isPrefill &&
                                 backend.liveReasoning.length === 0 &&
                                 backend.liveContent.length === 0 &&
                                 backend.liveToolCalls.length === 0
                        Layout.fillWidth: true
                        Layout.topMargin: 6
                        font.family: "monospace"
                        font.pixelSize: 11
                        color: "#fbbf24"
                        wrapMode: Text.Wrap
                        text: backend.livePromptDone > 0
                            ? qsTr("Prefilling prompt (%1 / %2 tokens)…").arg(backend.livePromptDone).arg(backend.livePromptTokens)
                            : qsTr("Prefilling prompt (%1 tokens)…").arg(backend.livePromptTokens)
                    }

                    Rectangle {
                        visible: root.showThinking && backend.liveReasoning.length > 0
                        Layout.fillWidth: true
                        implicitHeight: thinkEdit.contentHeight + 24
                        radius: Math.min(4, root.cornerRadius)
                        color: "#150a0d"
                        border.width: 1
                        border.color: "#381c23"
                        clip: true

                        Rectangle {
                            anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                            width: 2; color: "#e4b267"
                        }

                        Text {
                            anchors.left: parent.left; anchors.leftMargin: 9
                            anchors.top: parent.top; anchors.topMargin: 4
                            text: qsTr("THINKING")
                            font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#e4b267"
                        }

                        TextEdit {
                            id: thinkEdit
                            anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                            anchors.leftMargin: 9; anchors.rightMargin: 8; anchors.topMargin: 16
                            readOnly: true
                            selectByMouse: true
                            wrapMode: TextEdit.Wrap
                            font.family: "monospace"
                            font.pixelSize: 11
                            color: "#c29fa7"
                            selectionColor: Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.35)
                            text: backend.liveReasoning +
                                  (root.isGenerating && backend.liveContent.length === 0 && root.cursorOn ? " ▍" : "")
                        }
                    }

                    TextEdit {
                        visible: backend.liveContent.length > 0 ||
                                 (root.isGenerating && (!root.showThinking || backend.liveReasoning.length === 0))
                        Layout.fillWidth: true
                        readOnly: true
                        selectByMouse: true
                        wrapMode: TextEdit.Wrap
                        font.pixelSize: 12
                        color: root.textPrimary
                        selectionColor: Qt.rgba(Qt.color(root.accentColor).r, Qt.color(root.accentColor).g, Qt.color(root.accentColor).b, 0.35)
                        text: backend.liveContent + (root.isGenerating && root.cursorOn ? "▍" : "")
                    }

                    Repeater {
                        model: backend.liveToolCalls
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: tcCol.implicitHeight + 12
                            radius: Math.min(4, root.cornerRadius)
                            color: "#1b0d12"
                            border.width: 1
                            border.color: "#5c2635"
                            clip: true

                            Rectangle {
                                anchors.left: parent.left; anchors.top: parent.top; anchors.bottom: parent.bottom
                                width: 2; color: "#e4b267"
                            }

                            ColumnLayout {
                                id: tcCol
                                anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                                anchors.leftMargin: 9; anchors.rightMargin: 8; anchors.topMargin: 6
                                spacing: 3

                                Text {
                                    text: "⚙ " + (modelData.name || qsTr("tool_call"))
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#f2c57c"
                                }
                                TextEdit {
                                    Layout.fillWidth: true
                                    readOnly: true
                                    selectByMouse: true
                                    wrapMode: TextEdit.WrapAnywhere
                                    font.family: "monospace"; font.pixelSize: 10; color: "#e5cfd2"
                                    text: modelData.arguments || "{}"
                                }
                            }
                        }
                    }
                }
            }

            MiniPill {
                visible: !root.followOutput && backend.liveActive
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                anchors.margins: 10
                text: qsTr("↓ Follow live")
                active: true
                activeColor: "#22c55e"
                onClicked: {
                    root.followOutput = true;
                    root.scrollToBottom();
                }
            }
        }
    }
}
