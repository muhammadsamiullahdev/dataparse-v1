# DataParse Final Year Defence: Questions and Answers

Use these as speaking notes, not scripts to memorize word for word. Explain what the implemented prototype does, name its limits clearly, and relate each answer to the demo you are showing.

## 1. Opening and project overview

### 1. What is DataParse?
DataParse is a receipt and invoice processing system. It accepts a scanned image or PDF, extracts structured information such as vendor, date, line items and totals, checks financial consistency, and lets a person review uncertain results before exporting them.

### 2. What problem does it solve?
Manually transferring receipt data into records takes time and is vulnerable to transcription mistakes. DataParse automates the first pass and highlights values that need attention, while retaining human review for financial reliability.

### 3. Who is the intended user?
The prototype is aimed at an operator or finance reviewer who needs to digitize and verify receipts or invoices. It demonstrates the workflow; it is not yet a multi-tenant enterprise accounting platform.

### 4. What is the main contribution of the project?
The contribution is the integration of OCR, language-model-based field extraction, deterministic arithmetic verification, visual source alignment, human correction, and export in one workflow. The arithmetic layer can catch internal inconsistencies even when model output looks plausible.

### 5. What happens from upload to export?
The client uploads a receipt or invoice to the FastAPI backend. The backend stores the file, runs image preparation and OCR, sends recognized content to the extraction model, validates and stores the structured result, checks the totals, and returns a status. The web or mobile client presents the result for review, edits can be recorded and re-verified, and the user can export the data.

### 6. What does “human in the loop” mean here?
When confidence is low or arithmetic checks fail, the document can be routed for review. The reviewer can compare extracted fields with the source image, correct values, and run verification again. The system supports an audit history, although current operator identity is not authenticated, so this is not a compliance-grade attribution trail.

## 2. Architecture and system design

### 7. Why did you use a multi-stage pipeline?
OCR is good at locating and recognizing printed text, while a language model can use context to interpret the text as fields and line items. Separating those tasks makes the pipeline easier to inspect and lets deterministic validation catch errors after extraction.

### 8. Describe the main system components.
The clients are a Next.js web frontend and an Expo/React Native mobile app. Both call a FastAPI service. The service coordinates preprocessing, RapidOCR, Qwen extraction, verification and persistence through SQLAlchemy, and provides document, audit, job and export endpoints.

### 9. Why use a REST API between clients and the backend?
It gives web and mobile a shared, language-neutral interface. The backend owns model inference and business rules, while clients handle interaction and presentation. This avoids embedding separate extraction logic in each UI.

### 10. How do you handle long-running model inference?
Upload can use asynchronous background-task mode and return a job ID immediately. The client polls the job-status endpoint while the server reports progress and eventual results. The current job manager/background task approach is suitable for a prototype; production should use a durable queue and shared job store so jobs survive restarts and can be distributed across workers.

### 11. What are the main document states?
The workflow distinguishes processing, verified, requires-audit and rejected outcomes. A document is not considered accepted just because extraction returned JSON: confidence and arithmetic checks also influence routing.

### 12. What happens if a processing stage fails?
The backend should return a clear error/status and preserve enough context to diagnose the failure. In a production deployment I would add durable retries, structured error categories, monitoring and a recovery path for stuck jobs; the current prototype’s in-process job tracking is not a substitute for those mechanisms.

### 13. How does the web/mobile client communicate with a local backend?
Both use the same API contract. The mobile app uses a platform-specific base URL for the iOS simulator and Android emulator because `localhost` inside an emulator refers to the emulator itself, not necessarily the host machine. On a physical device, the host must be reachable over the network and configured accordingly.

### 14. How would you scale the architecture?
I would put the API behind a reverse proxy, use PostgreSQL, object storage for source files, a durable queue such as Celery with Redis or RabbitMQ, and separate inference workers with resource-aware concurrency. I would add authentication, rate limits, observability and horizontal scaling only after measuring workload and latency.

## 3. OCR, image processing and layout

### 15. What is OCR?
Optical character recognition converts text visible in an image or scanned page into machine-readable text. In DataParse it also provides text geometry that can help associate extracted fields with regions of the original document.

### 16. Which OCR engine does the project use?
The primary OCR path uses RapidOCR with ONNX-based detection and recognition components (DBNet and SVTR). The pipeline represents recognized text as tokens/lines with bounding-box coordinates. The code has a fallback path when the preferred OCR package is unavailable; the active runtime path should be confirmed in the demo environment before claiming which engine processed a particular file.

### 17. Why preprocess images?
Receipts can be rotated, faint, noisy or unevenly lit. Deskewing, contrast adjustment, denoising and resizing can make characters easier to recognize. Preprocessing can also damage small characters if it is too aggressive, so preserving the original file and comparing results matters.

### 18. What is CLAHE?
Contrast Limited Adaptive Histogram Equalization improves local contrast in smaller image regions rather than applying one global contrast change. The contrast limit helps reduce noise amplification. It can help faint receipt text, but it is not guaranteed to improve every image.

### 19. Why use a target resolution and maximum image dimension?
The configured target is around 300 DPI, with a maximum image dimension to control memory and inference cost. Higher resolution can preserve small print, but very large images take longer and consume more memory. The system needs a consistent balance between legibility and resource use.

### 20. What is a bounding box and why show it?
A bounding box marks where a detected text token or line appears on the source page. The UI can use those coordinates to highlight source evidence while a reviewer checks a field. That improves traceability, but it does not prove that the extracted value is correct; the reviewer still compares it with the document.

### 21. How are the coordinates represented?
The OCR layer normalizes geometry to a 0–1000 coordinate grid and includes a page index. Normalization makes coordinates less dependent on one fixed pixel size. The client maps the normalized box onto the displayed image dimensions.

### 22. What makes receipts difficult for OCR?
Thermal paper fades, images may be skewed or blurred, tables have weak borders, and the same amount can appear in several contexts. Currencies, decimal separators, abbreviations, multi-line descriptions and tax labels also vary between vendors and countries.

### 23. Does OCR understand receipt meaning?
OCR primarily recognizes text and location; it does not reliably determine the business role of every number. The extraction model and validation rules interpret context such as which amount is a subtotal or which rows are purchased items.

## 4. Language model and AI concepts

### 24. Which language model does DataParse use?
The configuration identifies `Qwen/Qwen2.5-1.5B-Instruct` and loads a project LoRA adapter from `models/qwen2.5-receipt-adapter`. Inference uses the tokenizer’s chat template and deterministic generation settings (`do_sample=False`) with a bounded output length.

### 25. Why use an instruction-tuned model?
An instruction-tuned model is designed to follow a structured request, so it can be prompted to return receipt information in a defined JSON shape. It still can make mistakes; schema checks and arithmetic validation remain necessary.

### 26. What is fine-tuning?
Fine-tuning continues training a pretrained model on examples for a target task. Here the goal is to adapt the base model to receipt/invoice extraction conventions and the expected output structure.

### 27. What is LoRA?
Low-Rank Adaptation trains small low-rank update matrices attached to selected model layers rather than updating every original parameter. This reduces trainable parameter count and makes task adaptation more practical with limited compute. The project loads the adapter alongside the base model.

### 28. What is QLoRA?
QLoRA combines quantized base-model weights with LoRA training. The project’s training metrics artifact records a 4-bit NF4 setup, rank 16 and alpha 32. Quantization reduces memory use; it can involve accuracy/compute trade-offs and does not itself make extraction reliable.

### 29. What does 4-bit NF4 mean?
The base model weights are represented using a four-bit quantized format, with NF4 designed for weight distributions typical of neural networks. It reduces memory requirements compared with full precision, while adapter weights are trained separately. It is a storage/compute technique, not a measure of model accuracy.

### 30. How does the model receive information from the receipt?
The OCR text and, where applicable, layout information are assembled into the prompt/context the extractor uses to produce structured fields. This is a text-centric extraction pipeline; it should not be described as a fully multimodal vision-language model unless the deployed inference path actually feeds image pixels to the model.

### 31. How do you constrain model output to JSON?
The prompt requests a defined structure, the model output is cleaned/parsed as JSON, and invalid output is handled through parsing/fallback logic. A successful JSON parse only means syntactic structure was obtained; the field values can still be wrong, so schema and business-rule checks follow.

### 32. Why use deterministic generation?
With sampling disabled, the same input and model configuration are more likely to produce repeatable output, which helps debugging and comparison. Deterministic decoding does not guarantee correctness and results can still vary with model version, prompt, hardware/runtime or preprocessing changes.

### 33. What is hallucination in this context?
It is when a model invents or misstates a value that is not supported by the receipt, such as filling a missing tax amount. DataParse addresses this by checking output structure, comparing fields with OCR/layout evidence where possible, checking arithmetic, and routing questionable documents to review. None of those steps proves every extracted value came from the source.

### 34. Why not use only regular expressions?
Rules and patterns work well for known formats but receipts vary widely in wording and layout. A language model can use context across lines, while deterministic rules are better for exact arithmetic and constraints. Combining them uses each approach where it is strongest.

### 35. Why not let the language model calculate totals?
Language models are probabilistic text generators and arithmetic can be unreliable. DataParse uses Python `Decimal` for financial calculations because fixed-point decimal arithmetic is appropriate for currency. The model extracts candidate values; deterministic code checks their consistency.

## 5. Verification, confidence and human review

### 36. What financial checks does the math engine perform?
It checks that the sum of quantity × unit price matches the subtotal, that subtotal − discount + tax + shipping/service + tip matches the grand total, and that the sum of line totals matches the subtotal. It also flags negative tax and tax above 50% of subtotal as a sanity warning/error flag. The 50% rule is a heuristic, not a universal tax law.

### 37. Why use `Decimal` rather than `float` for money?
Binary floating-point cannot represent many decimal fractions exactly, which can create small rounding artifacts. Decimal arithmetic represents base-10 monetary values more directly and applies explicit two-decimal rounding. The current exact tolerance is configured as 0.00, so any nonzero discrepancy in the core checks fails.

### 38. Does a passed arithmetic check prove the receipt is correct?
No. It proves that the extracted numbers are internally consistent under the implemented equations. A wrong value can still pass if multiple fields are wrong in a consistent way, and the checks cannot confirm that the receipt itself is authentic.

### 39. How is confidence calculated?
The router combines confidence for vendor (15%), invoice date (10%), grand total (35%), subtotal (20%) and line items (20%). It also applies a 0.70 minimum for subtotal and grand total, and the configured overall threshold is 0.85. Confidence is a routing signal, not a statistically calibrated probability unless calibration has been measured.

### 40. When is a document routed for audit?
The route considers low composite confidence, critical financial fields below their minimum, failed arithmetic checks, and empty/unintelligible documents. These conditions produce review or rejection outcomes rather than silently treating every extraction as verified.

### 41. What happens after a reviewer corrects a value?
The correction endpoint stores the changed field and an audit-log entry; line items can also be updated. The reviewer can then call re-verification, which reconstructs the extraction data from stored values and reruns the confidence and arithmetic rules.

### 42. What does discrepancy mean?
It is the accumulated absolute difference from the three core arithmetic comparisons: extension sum to subtotal, calculated grand total to extracted grand total, and line-total sum to subtotal. It is a diagnostic value; it does not measure OCR error or overall document accuracy.

### 43. How could the confidence score be improved?
First collect field-level ground truth on a clearly documented test set. Then compare model confidence with correctness, calibrate scores (for example with temperature scaling if justified), measure precision/recall at review thresholds, and choose thresholds based on the cost of a missed error versus human review effort.

## 6. Database and data management

### 44. What database does the prototype use?
The configured local database is SQLite. SQLAlchemy provides the object-relational mapping between Python models and relational tables. SQLite is convenient for a single-machine prototype because it needs little infrastructure.

### 45. What are the main entities and relationships?
A Document is the parent record. It has related LineItem rows and AuditLog entries, with cascading cleanup when a document is deleted. The document stores extracted summary values and metadata; line items store quantity, unit price, total, confidence and geometry-related information where available.

### 46. Why store line items separately?
Line items are a repeating group. A separate relational table avoids packing all rows into one document column, supports updates and queries per row, and lets the backend perform row-level consistency checks.

### 47. Why use an ORM?
SQLAlchemy maps Python objects to database records and provides query/session abstractions. It reduces repetitive SQL and helps keep persistence code organized. Developers still need to understand transactions, indexes, constraints and generated SQL.

### 48. What is a database migration?
A migration is a versioned change to a database schema, such as adding a column or changing a constraint. Alembic is included for managed migrations. There is also a small startup-time SQLite compatibility migration in the project; production changes should use deliberate, reviewed Alembic migrations rather than relying on ad hoc schema edits.

### 49. What are the limitations of SQLite here?
It is easy to run locally but has limited concurrent write capacity and is not the best choice for a horizontally scaled service with many workers. For production I would use PostgreSQL, define indexes and constraints, run migrations, and keep uploaded files in managed object storage.

### 50. How are monetary values stored?
The SQLAlchemy models use numeric/decimal-oriented columns for monetary values, while API and UI layers may serialize values for transport and display. At system boundaries, parsing and rounding rules must be explicit so a float conversion does not reintroduce precision ambiguity.

### 51. What is referential integrity?
It means related records remain consistent—for example, a line item or audit record should refer to an existing document. Foreign keys and transaction handling help enforce these relationships. The production database should also enable and verify its foreign-key constraints.

## 7. Backend and API concepts

### 52. Why FastAPI?
FastAPI provides typed request/response validation, async-compatible endpoints, dependency injection and generated OpenAPI documentation. It fits a Python project where the model and image-processing libraries are also Python-based.

### 53. What role does Pydantic play?
Pydantic models validate and serialize API payloads. This catches malformed input at the API boundary and documents expected request/response shapes. It cannot validate whether a receipt value is factually correct.

### 54. What API operations are important in the demo?
The main flow uses document upload and retrieval, asynchronous job status, verification/re-verification, audit queue and history, line-item updates, and JSON/CSV/Excel exports. The health endpoint provides basic service status.

### 55. Why validate file extension and size?
It prevents unsupported formats from entering the pipeline and caps resource use. Extension checks alone are not sufficient security: production should also inspect MIME/content signatures, scan files, limit page count and decompressed size, isolate parsers, and avoid trusting user-supplied filenames.

### 56. What is dependency injection in FastAPI?
FastAPI dependencies provide reusable resources such as a database session or shared service. The framework resolves them for each request, which helps keep route handlers focused and makes components easier to replace or test.

### 57. What is CORS and why does it matter?
Cross-Origin Resource Sharing is a browser policy governing whether a webpage from one origin may call an API at another origin. The backend must allow the frontend’s development/production origin intentionally. CORS is not authentication and does not protect the API from non-browser clients.

### 58. How are errors handled at the API boundary?
The backend uses HTTP error responses for conditions such as unsupported file types, oversized files and missing documents. A robust client should show a useful message and allow recovery; production should standardize error schemas and log internal details without exposing sensitive stack traces.

## 8. Frontend and mobile concepts

### 59. Why Next.js for the web frontend?
Next.js provides the React application structure, routing and production build tooling used for the web dashboard and audit workflow. The interface uses TypeScript and Tailwind CSS. The frontend calls the shared backend API rather than doing extraction itself.

### 60. What does TypeScript add?
TypeScript checks many type mismatches during development, such as accidentally treating a nullable amount as a guaranteed number. It improves maintainability but does not validate live network data unless runtime validation is also performed.

### 61. What is React state?
State is data that affects what a component renders, such as the currently selected document, filters or edited values. When state changes, React updates the relevant UI. Server data and form-edit state should be managed carefully so stale values do not overwrite newer backend results.

### 62. What is Zustand used for?
Zustand is included in the web stack as a small state-management library for shared client state. Local component state is still appropriate for UI details. The key design question is to keep one clear source of truth for each piece of data and avoid duplicated server state.

### 63. How does the web UI show source evidence?
The audit view displays the document and overlays/uses OCR bounding boxes so a reviewer can inspect the text region associated with extracted data. Canvas-based rendering supports zoom/pan and highlighting in the browser. The overlay is a review aid, not an independent verification result.

### 64. Why React Native with Expo for mobile?
React Native allows shared JavaScript/TypeScript UI code across iOS and Android, while Expo supplies development and native module tooling. The app uses native document/photo selection and sharing capabilities. Some platform-specific configuration and builds are still required.

### 65. Is the mobile app exactly the same code as the web app?
No. The apps share the API and product workflow, but web uses browser components and mobile uses React Native components and native platform APIs. Reusing the API contract and design system keeps behavior aligned while respecting platform interaction patterns.

### 66. How does mobile pick an image or PDF?
The Expo app uses document picker and image picker modules for selecting files or taking/choosing a photo. It sends the selected asset to the backend as multipart form data. Permissions and file URI handling need to be tested on both simulator and real devices.

### 67. What are simulators and emulators?
An iOS Simulator runs an Apple device environment on macOS; an Android Emulator runs an Android virtual device. They are useful for repeatable UI and integration checks, but do not fully reproduce device camera behavior, performance, network conditions or hardware-specific issues.

### 68. How do you keep web and mobile behavior consistent?
Both use the same backend endpoints and data model, and both expose the same core upload, review, correction and export flow. Shared API types/contracts and a checklist of user journeys help catch drift. Layouts can differ to fit the interaction patterns of each platform.

## 9. Testing, evaluation and limitations

### 69. How did you evaluate the extractor?
The project has a training-metrics artifact and a separate MoLab validation report. The report records the MoLab results on 447 samples: valid JSON 446/447 (99.78%), schema validity 438/447 (97.99%), and grand-total match 302/447 (67.56%); mean latency in that run was about 20.8 seconds. These are distinct artifacts/runs and should not be merged into one accuracy claim.

### 70. What do the training metrics say?
The training metrics artifact records QLoRA configuration and 1,421 training samples, 447 samples labeled validation, a final training loss around 0.355, validation loss around 0.232, 100% JSON validity in its reported test metric, and average inference latency around 6.68 seconds. Those numbers describe that artifact’s run and protocol; they are not interchangeable with the separate MoLab report.

### 71. There is a mismatch in split labels and latency. How do you explain it?
The saved training artifact labels 447 samples as validation, while the progress log describes 447 as test; the separate MoLab report evaluates 447 samples and records a different latency. I treat these as separate runs because their manifests and timing protocols are not reconciled. Before making a unified benchmark claim, I would publish one fixed split manifest, document hardware and warm-up, rerun evaluation, and report per-field metrics with confidence intervals.

### 72. Is 99.78% JSON validity the same as 99.78% extraction accuracy?
No. JSON validity measures whether the output can be parsed as JSON. It does not measure whether the vendor, date, amounts or line items match the ground truth. The MoLab report’s grand-total match result is a separate field-level measure and is much lower in that run.

### 73. What is the biggest current limitation?
The most important limitation is extraction reliability on financial fields: the reported MoLab grand-total match is 67.56%, so the current system should not be presented as safe for unattended financial processing. Additional limitations include incomplete reproducibility metadata, latency variation, no authenticated roles, and prototype-level job/storage operations.

### 74. What would you improve first?
I would first reconcile the dataset split and metric definitions, then rerun evaluation on a fixed held-out set with field-level exact/normalized metrics and monetary error. Next I would improve low-confidence handling, broaden data coverage, benchmark latency on documented hardware, and add authenticated audit roles and durable jobs.

### 75. What is a false positive or false negative in the review router?
A false positive is a correct extraction sent for human review, increasing workload. A false negative is an incorrect extraction automatically marked verified, which is more serious for financial use. Thresholds should be selected by measuring these outcomes and considering their costs.

### 76. What tests or builds have been completed?
The project progress log records 158 passing backend tests, successful web type/build checks, mobile type-checking, and iOS/Android simulator build/install/launch checks. These are recorded project results rather than checks rerun for this defence guide; I would show the current run output if the panel asks for a fresh verification.

### 77. What does the project not yet claim to do?
It does not claim perfect OCR, guaranteed extraction, document authenticity detection, unattended finance-grade processing, or production-ready multi-user security. It is a working prototype demonstrating an end-to-end workflow with deterministic checks and human review.

## 10. Security, privacy and production readiness

### 78. What sensitive data does the system handle?
Receipts may include names, addresses, purchase details and payment-related information. The system should minimize retained data, restrict access, use encrypted transport and storage, define retention/deletion rules, and avoid logging raw sensitive content unnecessarily.

### 79. Is the current audit trail secure and attributable?
It records changed fields and values, but the current operator ID is supplied/defaulted rather than backed by authenticated identity and role controls. Therefore it is useful for prototype traceability, but it should not be described as tamper-proof or compliance-grade. Production needs authentication, authorization and protected immutable audit storage.

### 80. What would you add before deploying publicly?
Authentication and role-based access, HTTPS, secure secrets, file-content validation and malware scanning, per-user data isolation, request throttling, durable background jobs, managed database/object storage, backup and retention policies, monitoring, and security review.

### 81. How would you protect uploaded files?
Use randomized storage keys, keep uploads outside a public web root, enforce size/page limits, inspect actual file content, scan where appropriate, restrict access by authenticated document ownership, and delete files under a documented retention policy. Also isolate PDF/image parsers and avoid executing uploaded content.

## 11. Common conceptual questions

### 82. What is an API?
An API is a defined interface that lets software components exchange requests and responses. DataParse’s clients use HTTP endpoints to upload documents, retrieve status/results, update corrections and request exports.

### 83. What is JSON?
JSON is a text format for structured key/value data and arrays. It is convenient for API communication, but valid JSON is only syntactically well-formed data; separate validation is needed for meaning and correctness.

### 84. What is a primary key and a foreign key?
A primary key uniquely identifies a row in a table. A foreign key refers to a related row, such as a line item’s document ID referring to its parent document. Together they support reliable relationships.

### 85. What is a transaction?
A transaction groups database operations so they commit together or roll back on failure. For example, editing line items and recording audit history should be handled consistently to avoid saving only part of a correction.

### 86. What is overfitting?
Overfitting occurs when a model learns patterns specific to training examples and performs poorly on unseen examples. A held-out test set, diverse receipts, clear split boundaries and monitoring train/validation behavior help detect it.

### 87. What is a validation set versus a test set?
A validation set is used during model development to compare choices and tune settings. A test set is held back for a final unbiased estimate. Reusing test results to tune the model makes them less independent; the DataParse artifacts need split-label reconciliation before claiming a clean final test score.

### 88. What is latency and throughput?
Latency is the time one request takes; throughput is how many requests the system can process per unit of time. A system can have acceptable average latency but poor throughput if only one inference worker can run at once. Report hardware, warm-up, batch/concurrency and percentile latency for meaningful comparisons.

### 89. What is a background job?
A background job is work executed outside the immediate request/response path. The API can return a job ID while OCR and model inference continue, allowing the UI to poll status instead of holding one HTTP connection open.

### 90. What is cross-platform development?
It is building apps for multiple operating systems using shared code and common product behavior. React Native shares much of the UI/business logic, but native permissions, navigation expectations, packaging and testing remain platform-specific.

## 12. Strong answers to difficult panel questions

### 91. “Your grand-total match is only 67.56%. Why should we consider this successful?”
That result shows the prototype is not ready for unattended financial use, and I would not present it as such. The project demonstrates a complete architecture for extraction, validation and human review, and the evaluation identifies where reliability must improve. The next milestone is a reproducible, field-level evaluation and reducing missed financial errors before any automation is trusted.

### 92. “If the model is uncertain, why not reject the document?”
Some low-confidence scans can still be corrected by a person, so review preserves useful work without forcing a complete restart. The system can reject empty or unintelligible documents, while routing uncertain but potentially recoverable ones to an audit queue.

### 93. “Can arithmetic verification detect fraud?”
No. It detects inconsistencies among extracted values, not authenticity, merchant identity or intentional manipulation. Fraud detection would require separate signals, policies and validated data, and should not be inferred from arithmetic consistency.

### 94. “Why have both math checks and a confidence score?”
They measure different things. Confidence estimates how certain the extractor/router is about fields, while math checks enforce exact relationships among the extracted amounts. High confidence can still accompany inconsistent values, and low confidence can occur even when the arithmetic happens to balance.

### 95. “What is the hardest engineering decision you made?”
A defensible answer is the separation of probabilistic extraction from deterministic financial verification. It lets the system use a model for variable layouts while keeping financial equations explicit and inspectable. Human review handles cases where neither model confidence nor arithmetic is enough to trust the result.

### 96. “What would you do differently if starting again?”
I would define the evaluation split and metric protocol first, including field-level ground truth, hardware and latency measurement. I would also agree on a versioned API/data contract before building both clients, and use a production-style migration and job queue earlier if deployment beyond one developer machine were a goal.

### 97. “What is the most important thing the panel should remember?”
DataParse is an assisted document-processing prototype: AI proposes structured receipt data, deterministic rules check its internal arithmetic, and a human remains responsible for uncertain cases. Its strongest claim is the integrated workflow, while evaluation shows that field accuracy still needs improvement.

## 13. Suggested concise demo narration

1. “I’ll start with the user problem: transferring receipt details manually is slow and error-prone.”
2. “Here I upload a sample. The backend processes it asynchronously so the interface stays responsive.”
3. “The result combines OCR-recognized content with model-extracted fields and line items.”
4. “These checks verify row extensions, subtotal relationships and the final total using decimal arithmetic.”
5. “When a value needs review, I can inspect the source region, edit it, see the correction history, and re-verify.”
6. “The same workflow is available in web and mobile clients through the shared API.”
7. “The reported evaluation also shows the current limits: JSON/schema validity is high in the recorded run, but grand-total matching needs substantial improvement, so the prototype requires human oversight.”

## Facts to keep straight during the defence

- Configured model: Qwen2.5-1.5B-Instruct with a local LoRA adapter.
- Primary OCR path: RapidOCR/ONNX; confirm runtime fallback before saying which engine processed a live sample.
- Backend: FastAPI, Pydantic, SQLAlchemy; configured local database: SQLite.
- Web: Next.js, React, TypeScript, Tailwind CSS; Zustand is included in dependencies.
- Mobile: Expo and React Native for iOS/Android.
- Confidence thresholds: overall 0.85 and critical subtotal/grand-total floor 0.70.
- Core arithmetic tolerance: configured as 0.00.
- MoLab report: 447 examples; 99.78% JSON validity, 97.99% schema validity, 67.56% grand-total match, about 20.8 s mean latency.
- Training artifact and MoLab report are separate runs. The split labels and latency protocols require reconciliation; never combine their metrics into one score.
- The tax-above-50%-of-subtotal condition is a heuristic sanity warning, not a universal rule.
- Arithmetic consistency is not proof of source correctness or authenticity.
- The app supports human review, but current operator attribution/authentication is not production grade.

## Project references

- [Architecture specification](DataParse_Hybrid_Project_Specification.md)
- [Progress log](progress_log.md)
