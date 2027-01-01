# Iteration receipts

Website-facing submissions use a Draft Spec with supporting evidence. A human reviewer must approve the Spec before implementation begins. The Spec records the intent, observable contract, verification plan, and permanent evidence.

For each submission, the separate receipt backend writes a sanitized JSON iteration receipt under this directory. The receipt summarizes the iteration and links its reviewed artifacts. Do not place secrets, credentials, cookies, session data, raw logs, private URLs, or host details in a receipt.

Receipt generation and schema are owned by that backend. This repository does not fabricate receipts or commit one without the backend output.
