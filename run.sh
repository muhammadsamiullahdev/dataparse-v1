#!/bin/bash
# ==============================================================================
# DataParse — Unified Full-Stack Application Launcher
# Starts FastAPI (port 8000), Next.js (port 3000), and both React Native
# simulators. Mode flags can limit the clients to start.
# ==============================================================================

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

RUN_IOS=1
RUN_ANDROID=1
for ARG in "$@"; do
    case "$ARG" in
        --ios) RUN_IOS=1 ;;
        --android) RUN_ANDROID=1 ;;
        --ios-only) RUN_IOS=1; RUN_ANDROID=0 ;;
        --android-only) RUN_IOS=0; RUN_ANDROID=1 ;;
        --web-only) RUN_IOS=0; RUN_ANDROID=0 ;;
        -h|--help)
            cat <<'HELP'
Usage: ./run.sh [--web-only | --ios-only | --android-only]

Starts the DataParse FastAPI backend, Next.js frontend, and both React Native
simulators by default. The mode flags can limit which clients are started.
Examples:
  ./run.sh                  Web + backend + iOS Simulator + Android Emulator
  ./run.sh --web-only       Web app + backend
  ./run.sh --ios-only       Web app + backend + iOS Simulator
  ./run.sh --android-only   Web app + backend + Android Emulator
HELP
            exit 0
            ;;
        *) echo "Unknown option: $ARG (use --help)" >&2; exit 2 ;;
    esac
done

# ANSI Colors
BOLD="\033[1m"
GREEN="\033[32m"
BLUE="\033[34m"
CYAN="\033[36m"
YELLOW="\033[33m"
RED="\033[31m"
RESET="\033[0m"

echo -e "${BOLD}${BLUE}==================================================================${RESET}"
echo -e "${BOLD}${CYAN}   🚀 DataParse — Two-Stage Intelligence Platform Launcher        ${RESET}"
echo -e "${BOLD}${BLUE}==================================================================${RESET}"

# 1. Environment Verification
if [ ! -x ".venv/bin/python" ] || ! .venv/bin/python -c "import uvicorn" 2>/dev/null; then
    echo -e "${RED}❌ Error: .venv is missing, broken, or incomplete.${RESET}"
    echo "Please recreate it with Python 3.11:"
    echo "  ~/.pyenv/versions/3.11.15/bin/python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    exit 1
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
    echo -e "${RED}❌ Error: Node.js / npm is not installed or not in PATH.${RESET}"
    echo "Please install Node.js first:"
    echo "  brew install node"
    exit 1
fi

if [ ! -d "frontend/node_modules" ]; then
    echo -e "${YELLOW}📦 Installing frontend dependencies...${RESET}"
    npm --prefix frontend install
fi

if { [ "$RUN_IOS" -eq 1 ] || [ "$RUN_ANDROID" -eq 1 ]; } && [ ! -d "mobile/node_modules" ]; then
    echo -e "${YELLOW}📦 Installing React Native dependencies...${RESET}"
    npm --prefix mobile install
fi

# 2. Port Conflict Prevention
mkdir -p storage
for PORT in 8000 3000; do
    STALE_PID=$(lsof -ti :$PORT 2>/dev/null || true)
    if [ -n "$STALE_PID" ]; then
        echo -e "${YELLOW}⚠️ Reclaiming port $PORT (terminating stale process $STALE_PID)...${RESET}"
        kill -9 $STALE_PID 2>/dev/null || true
        sleep 0.5
    fi
done

# 3. Process Cleanup Trap
BACKEND_PID=""
FRONTEND_PID=""
METRO_PID=""
ANDROID_EMULATOR_PID=""

cleanup() {
    local exit_code=$?
    trap - SIGINT SIGTERM EXIT
    echo ""
    echo -e "${YELLOW}🛑 Shutting down DataParse servers...${RESET}"
    if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill "$BACKEND_PID" 2>/dev/null || true
    fi
    if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill "$FRONTEND_PID" 2>/dev/null || true
    fi
    if [ -n "$METRO_PID" ] && kill -0 "$METRO_PID" 2>/dev/null; then
        kill "$METRO_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    echo -e "${GREEN}✓ All servers stopped cleanly. Goodbye!${RESET}"
    exit $exit_code
}
trap cleanup SIGINT SIGTERM EXIT

# 4. Start FastAPI Backend (Stage 1 RapidOCR + Stage 2 Qwen2.5-1.5B)
echo ""
echo -e "${BOLD}🧠 [1/2] Launching FastAPI Backend on http://127.0.0.1:8000 ...${RESET}"
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000 > storage/backend.log 2>&1 &
BACKEND_PID=$!

# 5. Wait for Backend Health Check (fail fast if uvicorn exits)
echo -e "${CYAN}⏳ Initializing Stage 2 Qwen2.5-1.5B Cognition Engine on MPS/CUDA...${RESET}"
MAX_WAIT=60
COUNT=0
ONLINE=0

while [ $COUNT -lt $MAX_WAIT ]; do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo -e "${RED}❌ Backend failed to start. Last 20 lines of storage/backend.log:${RESET}"
        tail -n 20 storage/backend.log 2>/dev/null || true
        exit 1
    fi
    if curl --noproxy '*' -s http://127.0.0.1:8000/api/v1/health >/dev/null 2>&1; then
        ONLINE=1
        break
    fi
    sleep 1
    COUNT=$((COUNT + 1))
done

if [ $ONLINE -eq 1 ]; then
    echo -e "${GREEN}✓ Backend is healthy and AI models are ready!${RESET}"
else
    echo -e "${YELLOW}⚠️ Notice: Backend still warming up, proceeding to launch frontend...${RESET}"
fi

# 6. Start Next.js Frontend (Turbopack)
echo ""
echo -e "${BOLD}💻 Launching Next.js Frontend on http://localhost:3000 ...${RESET}"
echo -e "${BOLD}${BLUE}==================================================================${RESET}"
echo -e "  ${GREEN}●${RESET} ${BOLD}Web Application:${RESET}  ${CYAN}http://localhost:3000${RESET}"
echo -e "  ${GREEN}●${RESET} ${BOLD}REST API Gateway:${RESET} ${CYAN}http://127.0.0.1:8000${RESET}"
echo -e "  ${GREEN}●${RESET} ${BOLD}Swagger Docs:${RESET}     ${CYAN}http://127.0.0.1:8000/docs${RESET}"
echo -e "  ${GREEN}●${RESET} ${BOLD}Backend Log File:${RESET} ${CYAN}storage/backend.log${RESET}"
if [ "$RUN_IOS" -eq 1 ] || [ "$RUN_ANDROID" -eq 1 ]; then
    echo -e "  ${GREEN}●${RESET} ${BOLD}React Native Metro:${RESET} ${CYAN}http://127.0.0.1:8081${RESET}"
fi
echo -e "${BOLD}${BLUE}==================================================================${RESET}"
echo -e "${BOLD}💡 Press ${RED}Ctrl+C${RESET}${BOLD} at any time to stop both servers together.${RESET}"
echo ""

npm --prefix frontend run dev &
FRONTEND_PID=$!

# 7. Boot requested simulators, start one shared Metro server, and launch apps.
if [ "$RUN_IOS" -eq 1 ] || [ "$RUN_ANDROID" -eq 1 ]; then
    if [ "$RUN_IOS" -eq 1 ] && ! command -v xcrun >/dev/null 2>&1; then
        echo -e "${RED}❌ iOS Simulator requires Xcode Command Line Tools (xcrun).${RESET}"
        exit 1
    fi

    ANDROID_ADB=""
    ANDROID_EMULATOR=""
    if [ "$RUN_ANDROID" -eq 1 ]; then
        ANDROID_SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
        ANDROID_HOME="$ANDROID_SDK_DIR"
        ANDROID_SDK_ROOT="$ANDROID_SDK_DIR"
        ANDROID_USER_HOME="${ANDROID_USER_HOME:-$HOME/.android}"
        ANDROID_AVD_HOME="${ANDROID_AVD_HOME:-$ANDROID_USER_HOME/avd}"
        # Android Studio stores this project's AVD here; prefer it if a GUI
        # launcher supplied stale Android user-home variables.
        if [ -f "$HOME/.android/avd/${ANDROID_AVD_NAME:-Medium_Phone_API_37.0}.ini" ]; then
            ANDROID_USER_HOME="$HOME/.android"
            ANDROID_AVD_HOME="$HOME/.android/avd"
        fi
        export ANDROID_HOME ANDROID_SDK_ROOT ANDROID_USER_HOME ANDROID_AVD_HOME
        if [ -x "$ANDROID_SDK_DIR/platform-tools/adb" ]; then
            ANDROID_ADB="$ANDROID_SDK_DIR/platform-tools/adb"
        elif command -v adb >/dev/null 2>&1; then
            ANDROID_ADB="$(command -v adb)"
        else
            echo -e "${RED}❌ Android Emulator requires Android SDK platform-tools (adb).${RESET}"
            exit 1
        fi
        if [ -x "$ANDROID_SDK_DIR/emulator/emulator" ]; then
            ANDROID_EMULATOR="$ANDROID_SDK_DIR/emulator/emulator"
        else
            echo -e "${RED}❌ Android Emulator executable not found under $ANDROID_SDK_DIR.${RESET}"
            exit 1
        fi
    fi

    if [ "$RUN_IOS" -eq 1 ]; then
        IOS_SIMULATOR_NAME="${IOS_SIMULATOR_NAME:-iPhone 17}"
        export IOS_SIMULATOR_NAME
        IOS_UDID=$(xcrun simctl list devices available -j | /usr/bin/python3 -c 'import json,os,sys; d=json.load(sys.stdin); name=os.environ["IOS_SIMULATOR_NAME"]; found=[x["udid"] for xs in d["devices"].values() for x in xs if x["name"] == name]; print(found[0] if found else "")')
        if [ -z "$IOS_UDID" ]; then
            echo -e "${RED}❌ iOS Simulator '$IOS_SIMULATOR_NAME' is not installed. Set IOS_SIMULATOR_NAME to an available device.${RESET}"
            exit 1
        fi
        echo -e "${BOLD}🍎 Booting $IOS_SIMULATOR_NAME...${RESET}"
        xcrun simctl boot "$IOS_UDID" 2>/dev/null || true
        DEVICE_HUB="$(xcode-select -p)/../Applications/DeviceHub.app"
        if [ -d "$DEVICE_HUB" ]; then
            open "$DEVICE_HUB"
        else
            echo -e "${RED}❌ Device Hub was not found in the selected Xcode installation: $DEVICE_HUB${RESET}"
            exit 1
        fi
        xcrun simctl bootstatus "$IOS_UDID" -b
    fi

    if [ "$RUN_ANDROID" -eq 1 ]; then
        ANDROID_AVD_NAME="${ANDROID_AVD_NAME:-Medium_Phone_API_37.0}"
        AVAILABLE_AVDS=$("$ANDROID_EMULATOR" -list-avds 2>&1 | tr -d '\r' || true)
        if ! printf '%s\n' "$AVAILABLE_AVDS" | grep -Fqx "$ANDROID_AVD_NAME"; then
            echo -e "${RED}❌ Android AVD '$ANDROID_AVD_NAME' was not found.${RESET}"
            echo "Android SDK: $ANDROID_SDK_DIR"
            echo "Android user home: $ANDROID_USER_HOME"
            echo "Android AVD directory: $ANDROID_AVD_HOME"
            echo "AVDs reported by the emulator: ${AVAILABLE_AVDS:-<none>}"
            echo "Set ANDROID_AVD_NAME to an available AVD or correct the Android SDK/AVD environment paths."
            exit 1
        fi
        RUNNING_AVD=""
        RUNNING_EMULATOR=$("$ANDROID_ADB" devices | awk '/^emulator-[0-9]+[[:space:]]+device$/ {print $1; exit}')
        if [ -n "$RUNNING_EMULATOR" ]; then
            RUNNING_AVD=$("$ANDROID_ADB" -s "$RUNNING_EMULATOR" emu avd name 2>/dev/null | head -n 1 | tr -d '\r')
        fi
        if [ "$RUNNING_AVD" != "$ANDROID_AVD_NAME" ]; then
            echo -e "${BOLD}🤖 Booting Android AVD $ANDROID_AVD_NAME...${RESET}"
            "$ANDROID_EMULATOR" -avd "$ANDROID_AVD_NAME" -netdelay none -netspeed full >/dev/null 2>&1 &
            ANDROID_EMULATOR_PID=$!
        fi
        "$ANDROID_ADB" wait-for-device
        ANDROID_BOOTED=0
        COUNT=0
        while [ "$COUNT" -lt 180 ]; do
            if "$ANDROID_ADB" shell getprop sys.boot_completed 2>/dev/null | grep -q '^1'; then
                ANDROID_BOOTED=1
                break
            fi
            sleep 1
            COUNT=$((COUNT + 1))
        done
        if [ "$ANDROID_BOOTED" -ne 1 ]; then
            echo -e "${RED}❌ Android Emulator did not finish booting.${RESET}"
            exit 1
        fi
        "$ANDROID_ADB" reverse tcp:8081 tcp:8081 >/dev/null 2>&1 || true
    fi

    echo ""
    echo -e "${BOLD}📱 Starting Expo development server on port 8081...${RESET}"
    # LAN mode binds Metro on an emulator-reachable host interface; localhost-only
    # binding works for iOS Simulator but fails on Android Emulator (10.0.2.2).
    npm --prefix mobile run start -- --dev-client --lan > storage/mobile.log 2>&1 &
    METRO_PID=$!
    METRO_ONLINE=0
    COUNT=0
    while [ "$COUNT" -lt 60 ]; do
        if ! kill -0 "$METRO_PID" 2>/dev/null; then
            echo -e "${RED}❌ Expo Metro failed to start. Last 30 lines of storage/mobile.log:${RESET}"
            tail -n 30 storage/mobile.log 2>/dev/null || true
            exit 1
        fi
        if curl --noproxy '*' -fsS http://127.0.0.1:8081/status >/dev/null 2>&1; then
            METRO_ONLINE=1
            break
        fi
        sleep 1
        COUNT=$((COUNT + 1))
    done
    if [ "$METRO_ONLINE" -ne 1 ]; then
        echo -e "${RED}❌ Expo Metro did not become ready. Check storage/mobile.log.${RESET}"
        exit 1
    fi

    if [ "$RUN_IOS" -eq 1 ]; then
        echo -e "${BOLD}🍎 Building/installing the iOS Simulator app...${RESET}"
        if ! xcodebuild -workspace mobile/ios/DataParse.xcworkspace -scheme DataParse -configuration Debug -sdk iphonesimulator -destination "id=$IOS_UDID" -derivedDataPath mobile/ios/build CODE_SIGNING_ALLOWED=NO build > storage/ios-build.log 2>&1; then
            echo -e "${RED}❌ iOS build failed. Last 80 lines of storage/ios-build.log:${RESET}"
            tail -n 80 storage/ios-build.log
            exit 1
        fi
        IOS_APP="mobile/ios/build/Build/Products/Debug-iphonesimulator/DataParse.app"
        if [ ! -d "$IOS_APP" ]; then
            echo -e "${RED}❌ iOS build finished without producing $IOS_APP.${RESET}"
            exit 1
        fi
        xcrun simctl install "$IOS_UDID" "$IOS_APP"
        xcrun simctl launch "$IOS_UDID" com.dataparse.mobile
    fi

    if [ "$RUN_ANDROID" -eq 1 ]; then
        # Route the booted emulator to Metro before Expo launches the app.
        "$ANDROID_ADB" reverse tcp:8081 tcp:8081 >/dev/null 2>&1 || true
        echo -e "${BOLD}🤖 Building/installing the Android Emulator app...${RESET}"
        npm --prefix mobile run android -- --no-bundler --device "$ANDROID_AVD_NAME"
        # Route the emulator's localhost:8081 to Metro on the host Mac.
        "$ANDROID_ADB" reverse tcp:8081 tcp:8081 >/dev/null 2>&1 || true
        # Relaunch after setting up adb reverse so Metro is reachable immediately.
        "$ANDROID_ADB" shell am force-stop com.dataparse.mobile >/dev/null 2>&1 || true
        "$ANDROID_ADB" shell monkey -p com.dataparse.mobile 1 >/dev/null 2>&1 || true
    fi
fi

# Keep script running and wait for both
wait "$FRONTEND_PID"
