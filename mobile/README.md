# DataParse mobile app

React Native iOS and Android client for the existing DataParse FastAPI service. It uses Expo's native development builds and is separate from the Next.js web client.

## Run on the simulators

Start the backend from the repository root in one terminal:

```sh
./run.sh
```

Then build and launch either simulator from `mobile/`:

```sh
npm run ios
npm run android
```

For the iOS simulator, the default API URL is `http://127.0.0.1:8000`. The Android emulator uses `http://10.0.2.2:8000` to reach the host Mac. Override either default for a device or another API host by setting `EXPO_PUBLIC_API_BASE_URL`, for example:

```sh
EXPO_PUBLIC_API_BASE_URL=http://192.168.1.20:8000 npm start
```

Supported client workflows include document listing and filters, receipt image/PDF upload, camera capture, job progress, audit field and line editing, three financial checks, re-verification, correction history, and shared JSON/CSV/Excel exports. Image receipts render with selectable spatial overlays. PDF upload is supported; the first mobile version shows a PDF preview notice in the audit screen because it does not yet bundle a native PDF renderer.
