A# send_email.py
import smtplib, os
from email.message import EmailMessage

def send_email(sender_email, sender_password, receiver_email, subject, body, attachment_path):
    msg = EmailMessage()
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg.set_content(body)

    with open(attachment_path, "rb") as f:
        data = f.read()
        filename = os.path.basename(attachment_path)
    msg.add_attachment(data, maintype="text", subtype="csv", filename=filename)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender_email, sender_password)
        smtp.send_message(msg)
    print("Email sent to", receiver_email)

if __name__ == "__main__":
    sender = input("Sender email: ")
    pwd = input("App password: ")
    receiver = input("Receiver email: ")
    attach = input("Path to CSV: ")
    send_email(sender, pwd, receiver, "Attendance Report", "Please find attached attendance.", attach)
