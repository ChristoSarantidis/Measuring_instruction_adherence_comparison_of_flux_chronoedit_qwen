#!/usr/bin/env python3
"""
Send one email through Resend. Used by run_all_experiments.sh.

The API key is read from the RESEND_API_KEY environment variable (the shell script
sets it), so it never appears in the process list.

    python send_email.py --to you@example.com --subject "Qwen finished" --body-file report.txt
    
API key can be generated at https://resend.com/api-keys. The free plan allows 3000 emails per month.
"""

import argparse
import html
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser(description="Send an email with Resend.")
    ap.add_argument("--to", required=True)
    ap.add_argument("--sender", default="onboarding@resend.dev")
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body-file", help="Text file with the email body")
    ap.add_argument("--body", default="", help="Email body, if no file is given")
    args = ap.parse_args()

    key = os.environ.get("RESEND_API_KEY", "")
    if not key:
        print("Email not sent: RESEND_API_KEY is not set.")
        return 2

    body = args.body
    if args.body_file:
        with open(args.body_file, encoding="utf-8", errors="replace") as f:
            body = f.read()

    try:
        import resend
    except ImportError:
        print("Email not sent: the 'resend' package is not installed in this environment.")
        return 3

    resend.api_key = key
    params = {
        "from": args.sender,
        "to": [args.to],
        "subject": args.subject,
        # Monospace keeps the tables in the report lined up.
        "html": f'<pre style="font-family: monospace; font-size: 13px">{html.escape(body)}</pre>',
        "text": body,
    }

    for attempt in range(1, 4):
        try:
            result = resend.Emails.send(params)
            email_id = result.get("id", "") if isinstance(result, dict) else ""
            print(f"Email sent: {args.subject} {f'(id {email_id})' if email_id else ''}".rstrip())
            return 0
        except Exception as e:
            print(f"Email attempt {attempt} failed: {type(e).__name__}: {e}")
            if attempt < 3:
                time.sleep(15 * attempt)
    return 1


if __name__ == "__main__":
    sys.exit(main())
