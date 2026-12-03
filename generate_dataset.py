import pandas as pd
import random
from pathlib import Path

random.seed(42)

templates = {
    "IT Support": [
        "The {device} in {place} is not working",
        "I cannot connect to the {network} network",
        "{device} keeps showing an error when I use it",
        "Please fix the {device} because it stopped working",
        "The {device} is very slow and keeps freezing",
        "I am unable to use the {device} in {place}",
        "There is a problem with the {network} connection",
        "The {device} has no power and will not start",
        "I need help troubleshooting my {device}",
        "The {device} is disconnected from the network"
    ],
    "Fees & Accounts": [
        "My {fee} payment is not reflected in the portal",
        "I need clarification about the {fee} fee amount",
        "The payment failed but money was deducted from my account",
        "Please help me download my fee receipt",
        "My account shows an incorrect pending fee balance",
        "I paid the fees yesterday but status still says unpaid",
        "I have a question regarding the payment deadline",
        "Please check the refund status for my payment",
        "The fee payment page is showing an error",
        "I need assistance with my fee transaction"
    ],
    "Academics": [
        "I cannot see my {academic} details",
        "There is an error in my {academic} record",
        "Please clarify the {academic} schedule",
        "My marks for the {academic} are missing",
        "I need help regarding the {academic} information",
        "The timetable for {academic} seems incorrect",
        "Please update the information about my {academic}",
        "I have a question about the {academic} process",
        "I cannot download my {academic} document",
        "The {academic} notification has not appeared"
    ],
    "Administration": [
        "I need to apply for a {admin_item}",
        "My {admin_item} has not been issued yet",
        "Please correct the details on my {admin_item}",
        "I need information about the {admin_item} procedure",
        "I submitted a request for {admin_item} but got no update",
        "Please help me with my {admin_item} request",
        "I need a duplicate copy of my {admin_item}",
        "The office has not responded to my {admin_item} request",
        "I have a question about the {admin_item} application",
        "Please update my administrative records"
    ],
    "Student Portal": [
        "I cannot log in to the student portal",
        "I forgot my portal password and need a reset",
        "The portal keeps logging me out",
        "My student portal account is locked",
        "I cannot upload documents to the portal",
        "The student portal page is not loading",
        "I am unable to access my profile",
        "The portal displays an error after login",
        "Please help me activate my portal account",
        "I cannot download files from the student portal"
    ]
}

words = {
    "device": ["computer", "desktop", "laptop", "printer", "projector", "keyboard", "monitor"],
    "place": ["library", "computer lab", "classroom", "office", "lab 2", "lab 3"],
    "network": ["Wi-Fi", "campus", "college", "internet"],
    "fee": ["semester", "tuition", "exam", "hostel", "transport"],
    "academic": ["exam", "internal assessment", "marks", "timetable", "attendance", "hall ticket", "course registration"],
    "admin_item": ["ID card", "bonafide certificate", "transcript", "course certificate", "name correction", "leave approval"]
}

# Priority is assigned using simple rules to create labels for the training dataset.
def priority_for(category, ticket):
    t = ticket.lower()
    urgent_terms = ["completely", "exam", "locked", "deadline", "failed but money", "no power", "cannot log in"]
    if any(term in t for term in urgent_terms):
        return "High"
    if category in ["IT Support", "Student Portal"]:
        return random.choice(["Medium", "Medium", "High", "Low"])
    if category == "Fees & Accounts":
        return random.choice(["Medium", "Medium", "High", "Low"])
    return random.choice(["Low", "Low", "Medium", "High"])

rows=[]
for category, category_templates in templates.items():
    for _ in range(200):
        template=random.choice(category_templates)
        ticket=template.format(**{k:random.choice(v) for k,v in words.items()})
        # Add natural variations
        ticket=random.choice(["Please help. ", "", "Hello, ", "Urgent: ", "Hi support team, "])+ticket
        ticket += random.choice([".", " please assist.", " as soon as possible.", "!", ""])
        priority=priority_for(category,ticket)
        rows.append({"ticket_text":ticket, "category":category, "priority":priority})

random.shuffle(rows)
df=pd.DataFrame(rows)
out=Path(__file__).parent/"dataset"
out.mkdir(exist_ok=True)
df.to_csv(out/"tickets.csv",index=False)
print(f"Created {len(df)} tickets at {out/'tickets.csv'}")
print(df.head())
