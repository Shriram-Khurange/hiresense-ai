"""Create the first admin, or reset a password, from the terminal.

    python manage_users.py create-admin yourname
    python manage_users.py reset-password yourname
"""
import argparse
import getpass

import auth
import recruitment_db as rdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["create-admin", "reset-password"])
    parser.add_argument("username")
    args = parser.parse_args()
    rdb.init_db()
    auth.init_auth()
    password = getpass.getpass("Password (at least 10 characters): ")
    if password != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match.")
    try:
        if args.command == "create-admin":
            auth.create_user(args.username, password, "admin")
        else:
            auth.set_password(args.username, password)
    except ValueError as exc:
        raise SystemExit(str(exc))
    auth.log("terminal", args.command, args.username)
    print("Done.")


if __name__ == "__main__":
    main()
