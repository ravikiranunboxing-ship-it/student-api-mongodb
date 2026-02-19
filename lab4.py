#!/usr/bin/env python3
"""
lab4.py

Simple summarization + email agent using OpenAI.

Usage examples:
  python lab4.py --text-file notes.txt --recipient professor@university.edu --subject "Weekly Summary" --send
  python lab4.py --text "Long text..." --recipient test@example.com

Environment variables:
  OPENAI_API_KEY   - required for calling OpenAI
  SMTP_HOST        - SMTP server (optional; required if using --send)
  SMTP_PORT        - SMTP port (optional)
  SMTP_USER        - SMTP username (optional)
  SMTP_PASS        - SMTP password (optional)
  SMTP_TLS         - set to '1' to use STARTTLS

If --send is not provided the script will print the resulting email instead of sending.
"""
import os
import argparse
import openai
import sys
from email.message import EmailMessage
import smtplib
from dotenv import load_dotenv

load_dotenv()


def summarize_text(text: str, model: str = "gpt-3.5-turbo") -> str:
    if not text:
        return ""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set")
    openai.api_key = api_key

    prompt = (
        "You are a helpful assistant. Summarize the following content into a concise, professional email body. "
        "Keep it short (3-6 sentences) and include an actionable next step if appropriate.\n\n" + text
    )

    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.2,
        )
    except Exception as e:
        raise RuntimeError(f"OpenAI request failed: {e}")

    summary = resp["choices"][0]["message"]["content"].strip()
    return summary


def build_email(sender: str, recipient: str, subject: str, body: str) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)
    return msg


def send_email(msg: EmailMessage):
    host = os.getenv("SMTP_HOST")
    if not host:
        raise RuntimeError("SMTP_HOST not set; cannot send email")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASS")
    use_tls = os.getenv("SMTP_TLS", "1") == "1"

    with smtplib.SMTP(host, port, timeout=30) as s:
        s.ehlo()
        if use_tls:
            s.starttls()
            s.ehlo()
        if user and password:
            s.login(user, password)
        s.send_message(msg)


def main():
    p = argparse.ArgumentParser(description="Summarize text and optionally email the summary")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to summarize")
    group.add_argument("--text-file", help="Path to a text file to summarize")
    p.add_argument("--recipient", required=True, help="Email recipient")
    p.add_argument("--subject", default="Summary Report", help="Email subject")
    p.add_argument("--sender", default=os.getenv("SMTP_USER", "no-reply@example.com"), help="Email sender")
    p.add_argument("--model", default="gpt-3.5-turbo", help="OpenAI model to use")
    p.add_argument("--send", action="store_true", help="Actually send the email via SMTP")

    args = p.parse_args()

    if args.text_file:
        if not os.path.isfile(args.text_file):
            print("Error: text file not found", file=sys.stderr)
            sys.exit(2)
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = args.text

    print("Summarizing input...")
    try:
        summary = summarize_text(text, model=args.model)
    except Exception as e:
        print(f"Summarization failed: {e}", file=sys.stderr)
        sys.exit(1)

    email_body = summary + "\n\n--\nThis summary was generated automatically."

    msg = build_email(args.sender, args.recipient, args.subject, email_body)

    if args.send:
        try:
            send_email(msg)
            print("Email sent successfully to", args.recipient)
        except Exception as e:
            print(f"Failed to send email: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print("--- Generated Email (not sent) ---")
        print(msg)


if __name__ == "__main__":
    main()
