"""Set up, once, the Gmail account that every deployment's summary emails are sent from.
After this, anyone using Deploy only types the address(es) to send to.

  venv\\Scripts\\python.exe -I set_email_sender.py              set or change the sender (asks for the details)
  venv\\Scripts\\python.exe -I set_email_sender.py show         show which address is used
  venv\\Scripts\\python.exe -I set_email_sender.py test <to>    send a test email
  venv\\Scripts\\python.exe -I set_email_sender.py remove       stop sending emails

Gmail needs an *app password*, not your normal password:
  1. Turn on 2-Step Verification for the Google account.
  2. Open https://myaccount.google.com/apppasswords, create one (any name, e.g. "Tower check").
  3. Paste the 16 letters it shows when asked below.
The app password is stored encrypted (Windows DPAPI): only this Windows user on this PC can read it.
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deploy  # noqa: E402


def main(argv):
    cmd = argv[0] if argv else "set"
    if cmd == "show":
        a = deploy.sender_address()
        print(f"Emails are sent from: {a}" if a else "Email sending is not set up yet.")
    elif cmd == "remove":
        deploy.clear_sender()
        print("Removed. Deployments with email turned on will report that email is not set up.")
    elif cmd == "test":
        if len(argv) < 2:
            sys.exit("Usage: set_email_sender.py test you@example.com")
        if not deploy.get_sender():
            sys.exit("Email sending is not set up yet. Run set_email_sender.py first.")
        res = deploy.test_notify({"name": "Test email", "notify": {"when": "always", "email": {"to": argv[1], "attach": False}}})
        print("email:", res.get("email"))
    elif cmd == "set":
        print("Gmail needs" + __doc__.split("Gmail needs", 1)[1])
        addr = input("Gmail address to send from: ").strip()
        pw = getpass.getpass("App password (16 letters, hidden while you type): ")
        print("Checking with Gmail...")
        try:
            deploy.set_sender(addr, pw)
        except ValueError as e:
            sys.exit(str(e))
        except OSError as e:
            sys.exit(f"Could not reach Gmail: {e}")
        print(f"Saved. Summary emails will be sent from {addr}.")
        to = input("Send a test email now? Type an address, or press Enter to skip: ").strip()
        if to:
            main(["test", to])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
