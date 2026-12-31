"""
Urdu support for SignLangAI.

1. Interface:  install(app) translates every menu, button, label and message into Urdu and lays
   the window out right to left. The rest of the code stays in English: text is translated as Qt
   shows it (exact phrases first, then patterns for changing messages such as "Recording A: 3/40").
2. Output text: urdu_for(sign) gives the Urdu word a sign should type (built-in list for common
   words and the PSL alphabet, plus the user's own Urdu meanings, which win).
3. Speech:  speak_urdu(text) uses an installed Windows Urdu voice if there is one, otherwise the
   online Microsoft neural voice (pip install edge-tts, needs internet).

Developed by Muhammad Talha.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, Optional

LANG = "en"          # interface language: "en" or "ur" (set by install)
URDU_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def is_urdu(text: str) -> bool:
    return bool(URDU_RE.search(text or ""))


# ---------------------------------------------------------------------------
# 1. Interface translations (English core text -> Urdu). Leading symbols/emoji and trailing
#    spaces or punctuation are kept automatically, so "▶  Start" uses the entry for "Start".
# ---------------------------------------------------------------------------
UI: Dict[str, str] = {
    # window, toolbar
    "Sign Language Recognition": "اشاروں کی زبان کی پہچان",
    "Source": "ذریعہ", "Camera": "کیمرا", "Video file": "ویڈیو فائل", "Demo (no camera)": "ڈیمو (کیمرے کے بغیر)",
    "Start": "شروع کریں", "Stop": "روکیں", "Pause": "وقفہ", "Resume": "دوبارہ شروع", "Screenshot": "اسکرین شاٹ",
    "Record": "ریکارڈ", "Stop rec": "ریکارڈنگ بند", "Mirror": "آئینہ", "Points": "نقاط", "Skeleton": "ڈھانچہ",
    "Swap L/R": "بایاں/دایاں بدلیں", "Training tools": "تربیتی اوزار",
    "Tick this if your right hand is shown as Left (and left as Right)": "اگر آپ کا دایاں ہاتھ بایاں دکھائی دے تو اسے منتخب کریں",
    "Show the Train tab (record your own signs and train a model)": "تربیت کا ٹیب دکھائیں (اپنے اشارے ریکارڈ کریں اور ماڈل تربیت دیں)",
    "Language": "زبان", "Interface language": "انٹرفیس کی زبان", "Text": "متن",
    # account bar
    "Start session": "سیشن شروع کریں", "End session": "سیشن ختم کریں",
    "No session: nothing is being recorded": "کوئی سیشن نہیں: کچھ محفوظ نہیں ہو رہا",
    "Password": "پاس ورڈ", "Sign out": "سائن آؤٹ", "Patient": "مریض", "— choose a patient —": "— مریض منتخب کریں —",
    # tabs
    "Recognize": "پہچان", "Practice": "مشق", "Train": "تربیت", "ASL Chart": "ASL چارٹ", "Live": "براہِ راست",
    "Dashboard": "ڈیش بورڈ", "Users": "صارفین", "Audit log": "آڈٹ لاگ", "Overview": "جائزہ", "Patients": "مریض",
    "My children": "میرے بچے",
    # recognize tab
    "Show a hand sign to the camera": "کیمرے کو ہاتھ کا اشارہ دکھائیں",
    "Not sure — try adjusting your hand": "یقین نہیں — ہاتھ کو تھوڑا درست کریں",
    "Typed ✓": "لکھ دیا گیا ✓", "Hold steady to type it": "لکھنے کے لیے ہاتھ ساکن رکھیں",
    "Confidence": "اعتماد", "Hold steady": "ساکن رکھیں", "Hand: –": "ہاتھ: –", "Sentence": "جملہ",
    "Recognised letters appear here. You can also type to correct them.": "پہچانے گئے حروف یہاں آئیں گے۔ آپ انہیں لکھ کر درست بھی کر سکتے ہیں۔",
    "Space": "خالی جگہ", "Delete": "مٹائیں", "Clear": "صاف کریں", "Copy": "کاپی", "Save .txt": ".txt محفوظ کریں",
    "Speak": "بولیں", "Settings": "ترتیبات", "Hold time": "روکنے کا وقت", "Min confidence": "کم از کم اعتماد",
    "Add a space when the hand leaves the camera": "ہاتھ کیمرے سے ہٹنے پر خالی جگہ ڈالیں",
    "Speak each word aloud when it is finished": "ہر لفظ مکمل ہونے پر بول کر سنائیں",
    "Recogniser": "پہچاننے والا", "Built-in letter templates": "اندرونی حروف کے سانچے",
    "Standard model (included)": "معیاری ماڈل (شامل)", "My trained model": "میرا تربیت یافتہ ماڈل",
    "Start the camera when the app opens": "ایپ کھلنے پر کیمرا شروع کریں",
    "Output text": "لکھا جانے والا متن", "English": "انگریزی", "Urdu": "اردو", "English and Urdu": "انگریزی اور اردو",
    "Sentence copied to clipboard": "جملہ کاپی ہو گیا", "Ready": "تیار", "Stopped": "رک گیا", "Error": "خرابی",
    "Running": "چل رہا ہے", "Both hands": "دونوں ہاتھ", "both hands": "دونوں ہاتھ", "one hand": "ایک ہاتھ",
    "Starting camera...": "کیمرا شروع ہو رہا ہے...", "Loading hand tracker...": "ہاتھ ٹریکر لوڈ ہو رہا ہے...",
    "Camera stopped. Press  ▶ Start  to open it again.": "کیمرا رک گیا۔ دوبارہ کھولنے کے لیے  ▶ شروع کریں  دبائیں۔",
    "Press  ▶ Start  to open the camera\n\n(or run with --demo to try it without one)":
        "کیمرا کھولنے کے لیے  ▶ شروع کریں  دبائیں\n\n(یا کیمرے کے بغیر آزمانے کے لیے --demo استعمال کریں)",
    "DEMO MODE - simulated hand": "ڈیمو موڈ - مصنوعی ہاتھ", "The camera stopped sending frames.": "کیمرے نے تصاویر بھیجنا بند کر دیا۔",
    "Start the camera first": "پہلے کیمرا شروع کریں", "Start the camera first (▶ Start)": "پہلے کیمرا شروع کریں (▶ شروع کریں)",
    "Choose a video": "ویڈیو منتخب کریں", "Right": "دایاں", "Left": "بایاں", "Unknown": "نامعلوم", "Hands": "ہاتھ", "Hand": "ہاتھ",
    # practice
    "Make the sign shown below and hold it steady. Open the ASL Chart tab if you need a reminder.":
        "نیچے دکھایا گیا اشارہ بنائیں اور ساکن رکھیں۔ یاد دہانی کے لیے ASL چارٹ ٹیب کھولیں۔",
    "Sign this letter": "یہ حرف بنائیں", "I see: –": "مجھے دکھ رہا ہے: –", "Skip": "چھوڑیں", "Reset score": "اسکور صفر کریں",
    "Correct!": "درست!", "Great job!": "شاباش!", "Well done!": "بہت خوب!", "Super!": "زبردست!", "Amazing!": "کمال!",
    "Time for a short break!": "تھوڑے وقفے کا وقت!", "Letters in this game": "اس کھیل کے حروف",
    "No trained model yet. Tick \"Training tools\" and use the Train tab first.":
        "ابھی کوئی تربیت یافتہ ماڈل نہیں۔ پہلے \"تربیتی اوزار\" منتخب کریں اور تربیت کا ٹیب استعمال کریں۔",
    # train tab
    "New sign name, e.g. HELLO, THANK YOU, YES": "نئے اشارے کا نام، مثلاً HELLO یا شکریہ",
    "Add sign": "اشارہ شامل کریں", "Record samples": "نمونے ریکارڈ کریں", "samples": "نمونے",
    "Meaning: what this sign types and says, e.g. Stop, Ruko, Don't go": "معنی: یہ اشارہ کیا لکھے اور بولے، مثلاً رکو",
    "Urdu meaning: what this sign types in Urdu, e.g. شکریہ": "اردو معنی: یہ اشارہ اردو میں کیا لکھے، مثلاً شکریہ",
    "Save meaning": "معنی محفوظ کریں", "Save Urdu": "اردو محفوظ کریں", "Sign": "اشارہ", "Samples": "نمونے", "Types and says": "لکھتا اور بولتا ہے",
    "Urdu": "اردو", "Train model": "ماڈل کی تربیت", "Delete this sign's samples": "اس اشارے کے نمونے مٹائیں",
    "Delete all samples": "تمام نمونے مٹائیں", "Delete trained model": "تربیت یافتہ ماڈل مٹائیں",
    "Open data folder (samples, training history)": "ڈیٹا فولڈر کھولیں (نمونے، تربیت کی تاریخ)",
    "Training...": "تربیت جاری ہے...", " No trained model yet.": " ابھی کوئی تربیت یافتہ ماڈل نہیں۔",
    "(space)": "(خالی جگہ)", "(deletes)": "(مٹاتا ہے)",
    "Delete ALL recorded samples?": "تمام ریکارڈ شدہ نمونے مٹا دیں؟",
    "Delete your trained model? The app will go back to the standard model (or the built-in templates).":
        "اپنا تربیت یافتہ ماڈل مٹا دیں؟ ایپ معیاری ماڈل (یا اندرونی سانچوں) پر واپس چلی جائے گی۔",
    # recognizer modes (sign_engine.Recognizer.mode)
    "Built-in templates": "اندرونی سانچے", "Your trained model": "آپ کا تربیت یافتہ ماڈل", "Standard model": "معیاری ماڈل",
    # sessions, misc
    "Choose a patient first, or add one in the Dashboard.": "پہلے مریض منتخب کریں، یا ڈیش بورڈ میں نیا شامل کریں۔",
    "Password changed": "پاس ورڈ تبدیل ہو گیا", "You have signed out.": "آپ سائن آؤٹ ہو گئے ہیں۔",
    "Child": "بچہ", "Adult": "بالغ", "Show / hide password": "پاس ورڈ دکھائیں / چھپائیں",
    # sign in / accounts
    "Sign in": "سائن ان", "Sign in to continue": "جاری رکھنے کے لیے سائن ان کریں", "Create an account": "اکاؤنٹ بنائیں",
    "Forgot password?": "پاس ورڈ بھول گئے؟", "Create account": "اکاؤنٹ بنائیں", "← Back to sign in": "← سائن ان پر واپس",
    "Back to sign in": "سائن ان پر واپس", "Set new password": "نیا پاس ورڈ مقرر کریں",
    "First start: create the Admin account": "پہلی بار: ایڈمن اکاؤنٹ بنائیں", "Create Admin account": "ایڈمن اکاؤنٹ بنائیں",
    "Create a staff or guardian account": "عملے یا سرپرست کا اکاؤنٹ بنائیں",
    "Reset your password with your recovery code": "ریکوری کوڈ سے پاس ورڈ دوبارہ مقرر کریں",
    "Full name": "پورا نام", "Username": "صارف نام", "Email": "ای میل", "Username or email": "صارف نام یا ای میل",
    "Your full name": "آپ کا پورا نام", "3–20 letters, numbers, _ or .": "3 سے 20 حروف، ہندسے، _ یا .",
    "I am a": "میں ہوں", "Parent / Guardian": "والدین / سرپرست", "Recovery code": "ریکوری کوڈ",
    "New password": "نیا پاس ورڈ", "Current password": "موجودہ پاس ورڈ", "Current (or temporary) password": "موجودہ (یا عارضی) پاس ورڈ",
    "Confirm": "تصدیق", "Type the password again": "پاس ورڈ دوبارہ لکھیں",
    "At least 8 characters with a letter and a number": "کم از کم 8 حروف، ایک حرف اور ایک ہندسے کے ساتھ",
    "Change password": "پاس ورڈ تبدیل کریں", "Save your recovery code": "اپنا ریکوری کوڈ محفوظ کریں",
    "I have written down or saved my recovery code": "میں نے اپنا ریکوری کوڈ لکھ یا محفوظ کر لیا ہے",
    "Save recovery code": "ریکوری کوڈ محفوظ کریں", "Save to file...": "فائل میں محفوظ کریں...", "Continue": "جاری رکھیں",
    "Everything stays on this PC. No video or pictures are saved.": "سب کچھ اسی کمپیوٹر پر رہتا ہے۔ کوئی ویڈیو یا تصویر محفوظ نہیں ہوتی۔",
    "An Admin must <b>verify</b> your account before you can sign in.": "سائن ان سے پہلے ایڈمن کو آپ کے اکاؤنٹ کی <b>تصدیق</b> کرنی ہوگی۔",
    "Enter the recovery code you saved when you created your account. No code? Ask the Admin to give you a temporary password.":
        "وہ ریکوری کوڈ لکھیں جو آپ نے اکاؤنٹ بناتے وقت محفوظ کیا تھا۔ کوڈ نہیں؟ ایڈمن سے عارضی پاس ورڈ مانگیں۔",
    "This is your <b>recovery code</b>. If you forget your password, you can use it to set a new one without the internet. It is shown <b>only once</b>: write it down or save it somewhere safe, away from this PC.":
        "یہ آپ کا <b>ریکوری کوڈ</b> ہے۔ پاس ورڈ بھولنے پر آپ اس سے انٹرنیٹ کے بغیر نیا پاس ورڈ بنا سکتے ہیں۔ یہ <b>صرف ایک بار</b> دکھایا جاتا ہے: اسے لکھ لیں یا کسی محفوظ جگہ، اس کمپیوٹر سے دور، رکھیں۔",
    "Welcome! This is the first time the app has been opened on this PC. Create the <b>Admin</b> account: the Admin verifies other accounts, manages staff and can back up or delete records.":
        "خوش آمدید! یہ ایپ اس کمپیوٹر پر پہلی بار کھلی ہے۔ <b>ایڈمن</b> اکاؤنٹ بنائیں: ایڈمن دوسرے اکاؤنٹس کی تصدیق کرتا، عملے کا انتظام کرتا اور ریکارڈ کا بیک اپ یا حذف کر سکتا ہے۔",
    "Account created. An Admin needs to verify it before you can sign in.": "اکاؤنٹ بن گیا۔ سائن ان سے پہلے ایڈمن کو اس کی تصدیق کرنی ہوگی۔",
    "Password changed. Sign in with your new password.": "پاس ورڈ تبدیل ہو گیا۔ نئے پاس ورڈ سے سائن ان کریں۔",
    "Password changed. Your old recovery code no longer works.": "پاس ورڈ تبدیل ہو گیا۔ آپ کا پرانا ریکوری کوڈ اب کام نہیں کرے گا۔",
    "You signed in with a temporary password. Please choose your own password now.": "آپ نے عارضی پاس ورڈ سے سائن ان کیا ہے۔ براہِ کرم اب اپنا پاس ورڈ منتخب کریں۔",
    "Admin account created.": "ایڈمن اکاؤنٹ بن گیا۔", "Your account was created.": "آپ کا اکاؤنٹ بن گیا۔",
    "Passwords don't match yet": "پاس ورڈ ابھی میل نہیں کھاتے", "✓ Passwords match": "✓ پاس ورڈ میل کھاتے ہیں",
    "Database restored from backup. Please sign in again.": "ڈیٹا بیس بیک اپ سے بحال ہو گیا۔ براہِ کرم دوبارہ سائن ان کریں۔",
    # roles
    "Admin": "ایڈمن", "Therapist / Doctor / Teacher": "معالج / ڈاکٹر / استاد", "Guardian": "سرپرست",
    # patients
    "New patient": "نیا مریض", "Edit patient": "مریض میں ترمیم", "Patient's full name": "مریض کا پورا نام",
    "Child (under 18)": "بچہ (18 سال سے کم)", "Known": "معلوم", "Age group": "عمر کا گروپ", "Date of birth": "تاریخ پیدائش",
    "Hearing level": "سماعت کی سطح", "Parent / guardian": "والدین / سرپرست", "Required for children": "بچوں کے لیے ضروری",
    "Mother": "والدہ", "Father": "والد", "Grandparent": "دادا / دادی / نانا / نانی", "Sibling": "بہن / بھائی", "Carer": "نگہداشت کرنے والا",
    "Other": "دیگر", "— no login —": "— کوئی لاگ ان نہیں —", "Name": "نام", "Relation": "رشتہ", "Phone": "فون",
    "Guardian login": "سرپرست کا لاگ ان", "A linked guardian can sign in and see only this patient's progress.":
        "منسلک سرپرست سائن ان کر کے صرف اس مریض کی پیش رفت دیکھ سکتا ہے۔",
    "The parent or guardian has": "والدین یا سرپرست نے", "The patient has": "مریض نے",
    "Search by name": "نام سے تلاش کریں", "All": "سب", "Children": "بچے", "Adults": "بالغ",
    "e.g. Struggled with M and N, practise again next week.": "مثلاً M اور N میں مشکل ہوئی، اگلے ہفتے دوبارہ مشق کریں۔",
    "No activity yet. Press ▶ Start session to begin.": "ابھی کوئی سرگرمی نہیں۔ شروع کرنے کے لیے ▶ سیشن شروع کریں دبائیں۔",
    "New patient": "نیا مریض", "Edit": "ترمیم", "PDF report": "PDF رپورٹ", "Open records": "ریکارڈ کھولیں", "Back": "واپس",
    "Sessions today": "آج کے سیشن", "Seen in last 30 days": "پچھلے 30 دن میں دیکھے گئے", "Recent sessions": "حالیہ سیشن",
    "When": "کب", "With": "کے ساتھ", "Length": "دورانیہ", "Group": "گروپ", "Last visit": "آخری ملاقات", "Age": "عمر",
    "Hearing": "سماعت", "Accuracy": "درستگی", "Signs typed": "لکھے گئے اشارے", "Accuracy over time": "وقت کے ساتھ درستگی",
    "Letters (accuracy · tries)": "حروف (درستگی · کوششیں)", "Session history": "سیشن کی تاریخ", "Date": "تاریخ",
    "Activities": "سرگرمیاں", "Signs": "اشارے", "Answers": "جوابات", "Notes": "نوٹس", "Add note": "نوٹ شامل کریں",
    "Double-click a patient to open their records.": "ریکارڈ کھولنے کے لیے مریض پر ڈبل کلک کریں۔",
    "No sessions yet": "ابھی کوئی سیشن نہیں", "no phone": "فون نہیں", "none yet": "ابھی کچھ نہیں",
    "No practice answers yet.\nStart a session and use the Practice tab.": "ابھی مشق کے جوابات نہیں۔\nسیشن شروع کریں اور مشق کا ٹیب استعمال کریں۔",
    "Period": "مدت", "Sessions": "سیشن", "Total time": "کل وقت", "Practice answers": "مشق کے جوابات",
    "Practice accuracy": "مشق کی درستگی", "Best streak": "بہترین تسلسل", "Average time to a correct sign": "درست اشارے کا اوسط وقت",
    "Signs typed in Recognize": "پہچان میں لکھے گئے اشارے", "Letters mastered": "مہارت والے حروف", "Needs more practice": "مزید مشق درکار",
    "Not known": "معلوم نہیں", "Mild": "ہلکی", "Moderate": "درمیانی", "Severe": "شدید", "Profound": "انتہائی",
    "Cancel": "منسوخ", "Save": "محفوظ کریں", "Report saved": "رپورٹ محفوظ ہو گئی", "Data exported": "ڈیٹا برآمد ہو گیا",
    "Export patient data": "مریض کا ڈیٹا برآمد کریں", "Export data": "ڈیٹا برآمد کریں", "Save PDF report": "PDF رپورٹ محفوظ کریں",
    "Select a patient first.": "پہلے مریض منتخب کریں۔", "Copied.": "کاپی ہو گیا۔",
    "Spreadsheet (CSV): every activity": "اسپریڈشیٹ (CSV): ہر سرگرمی", "Full record (JSON): for a data request or transfer": "مکمل ریکارڈ (JSON): ڈیٹا کی درخواست یا منتقلی کے لیے",
    # admin pages
    "Staff and guardian accounts": "عملے اور سرپرستوں کے اکاؤنٹس", "Role": "کردار", "Status": "حیثیت", "Last sign-in": "آخری سائن ان",
    "Created": "بنایا گیا", "Verify / approve": "تصدیق / منظوری", "Set role": "کردار مقرر کریں", "Unlock": "کھولیں",
    "Temporary password": "عارضی پاس ورڈ", "Deactivate / activate": "غیر فعال / فعال کریں",
    "New accounts can't sign in until you verify them. Deactivated accounts keep their history but can't sign in.":
        "نئے اکاؤنٹس آپ کی تصدیق تک سائن ان نہیں کر سکتے۔ غیر فعال اکاؤنٹس کی تاریخ محفوظ رہتی ہے مگر وہ سائن ان نہیں کر سکتے۔",
    "Account verified": "اکاؤنٹ کی تصدیق ہو گئی", "Role changed": "کردار تبدیل ہو گیا", "Account unlocked": "اکاؤنٹ کھل گیا",
    "Account activated": "اکاؤنٹ فعال ہو گیا", "Account deactivated": "اکاؤنٹ غیر فعال ہو گیا", "Select an account first.": "پہلے اکاؤنٹ منتخب کریں۔",
    "Every sign-in, change, export and deletion, newest first. It can't be edited from the app.":
        "ہر سائن ان، تبدیلی، برآمد اور حذف، نئے سے پرانے۔ اسے ایپ سے تبدیل نہیں کیا جا سکتا۔",
    "Refresh": "تازہ کریں", "Export CSV": "CSV برآمد کریں", "Time": "وقت", "User": "صارف", "Action": "عمل", "Record": "ریکارڈ",
    "Detail": "تفصیل", "Filter by user, action or detail": "صارف، عمل یا تفصیل سے چھانٹیں",
    "Back up database...": "ڈیٹا بیس کا بیک اپ...", "Restore from backup...": "بیک اپ سے بحال کریں...", "Open backups folder": "بیک اپ فولڈر کھولیں",
    "Backup": "بیک اپ", "Restore backup": "بیک اپ بحال کریں", "Backup saved": "بیک اپ محفوظ ہو گیا", "Database restored": "ڈیٹا بیس بحال ہو گیا",
    "Back up database": "ڈیٹا بیس کا بیک اپ", "Choose a backup to restore": "بحالی کے لیے بیک اپ منتخب کریں", "Export audit log": "آڈٹ لاگ برآمد کریں",
    "Deactivated": "غیر فعال", "Active": "فعال", "Waiting for verification": "تصدیق کا انتظار", "Must change password": "پاس ورڈ بدلنا لازمی",
    "in progress": "جاری", "Documents": "دستاویزات",
    # message box buttons
    "OK": "ٹھیک ہے", "Yes": "ہاں", "No": "نہیں", "Open": "کھولیں", "Close": "بند کریں", "Discard": "رد کریں", "Retry": "دوبارہ کوشش",
    "Ignore": "نظر انداز", "Abort": "ختم کریں", "Apply": "لاگو کریں", "Reset": "ری سیٹ", "Help": "مدد",
    # sign language choice
    "Sign language": "اشاروں کی زبان", "ASL + PSL (all signs)": "ASL + PSL (تمام اشارے)",
    "ASL (English letters)": "ASL (انگریزی حروف)", "PSL (Urdu letters)": "PSL (اردو حروف)",
    "No PSL signs in the model yet. Import the PSL dataset and train (see the Train tab).":
        "ماڈل میں ابھی کوئی PSL اشارے نہیں۔ PSL ڈیٹاسیٹ درآمد کر کے تربیت دیں (تربیت کا ٹیب دیکھیں)۔",
    "No ASL signs in the model.": "ماڈل میں کوئی ASL اشارے نہیں۔",
    # dataset import
    "Import dataset (PSL / ASL from Hugging Face)...": "ڈیٹاسیٹ درآمد کریں (Hugging Face سے PSL / ASL)...",
    "Import a dataset from Hugging Face": "Hugging Face سے ڈیٹاسیٹ درآمد کریں",
    "Download a ready-made sign dataset and add it to your training samples. Your current samples are backed up first.":
        "تیار شدہ اشاروں کا ڈیٹاسیٹ ڈاؤن لوڈ کر کے اپنے تربیتی نمونوں میں شامل کریں۔ پہلے آپ کے موجودہ نمونوں کا بیک اپ بنتا ہے۔",
    "Dataset": "ڈیٹاسیٹ", "Pakistan Sign Language: alphabet and words (PSL)": "پاکستانی اشاروں کی زبان: حروف اور الفاظ (PSL)",
    "ASL fingerspelling letters": "ASL انگلیوں سے ہجے کے حروف", "A dataset folder already on this PC...": "اس کمپیوٹر پر پہلے سے موجود ڈیٹاسیٹ فولڈر...",
    "Hugging Face": "Hugging Face", "Sign in to Hugging Face...": "Hugging Face میں سائن ان کریں...", "Change account...": "اکاؤنٹ بدلیں...",
    "Not signed in. Downloads still work, but Hugging Face may slow them down (error 429).":
        "سائن ان نہیں۔ ڈاؤن لوڈ پھر بھی ہوگا، مگر Hugging Face رفتار کم کر سکتا ہے (خرابی 429)۔",
    "Most per sign": "ہر اشارے کے زیادہ سے زیادہ", "Replace earlier samples of the same signs (no duplicates if you import again)":
        "انہی اشاروں کے پرانے نمونے بدل دیں (دوبارہ درآمد پر نقل نہیں بنے گی)",
    "Train the model when the import finishes": "درآمد مکمل ہونے پر ماڈل کی تربیت کریں", "Progress appears here.": "پیش رفت یہاں دکھائی دے گی۔",
    "Start import": "درآمد شروع کریں", "Import again": "دوبارہ درآمد کریں", "Choose the dataset folder": "ڈیٹاسیٹ فولڈر منتخب کریں",
    "Choose the folder when you press Start (a PSL folder with .npy clips, or an ASL folder with .json samples).":
        "شروع دبانے پر فولڈر منتخب کریں (.npy کلپس والا PSL فولڈر، یا .json نمونوں والا ASL فولڈر)۔",
    "Close this window: training starts now.": "یہ ونڈو بند کریں: تربیت ابھی شروع ہوگی۔",
    "Import Data": "ڈیٹا درآمد کریں", "Rebuild": "دوبارہ بنائیں", "My image...": "میری تصویر...", "Drawn chart": "بنایا گیا چارٹ",
    "Save PNG...": "PNG محفوظ کریں...",
    "Import a PSL or ASL dataset from Hugging Face (or a folder on this PC)": "Hugging Face سے PSL یا ASL ڈیٹاسیٹ درآمد کریں (یا اس کمپیوٹر کا فولڈر)",
    "Draw the chart again from your recorded and imported samples": "اپنے ریکارڈ شدہ اور درآمد شدہ نمونوں سے چارٹ دوبارہ بنائیں",
    "Show a PSL chart picture of your own (one you are allowed to use) instead": "اس کے بجائے اپنی PSL چارٹ تصویر دکھائیں (جسے استعمال کرنے کی آپ کو اجازت ہو)",
    "Go back to the chart drawn from your samples": "اپنے نمونوں سے بنائے گئے چارٹ پر واپس جائیں",
    "Save the chart as a picture, e.g. for your report or booklet": "چارٹ کو تصویر کے طور پر محفوظ کریں، مثلاً رپورٹ یا کتابچے کے لیے",
    "No PSL signs yet. In the Train tab, press Import Data and choose PSL, or record signs named PSL ... or in Urdu. Then press Rebuild.":
        "ابھی کوئی PSL اشارے نہیں۔ تربیت کے ٹیب میں ڈیٹا درآمد کریں دبا کر PSL منتخب کریں، یا PSL ... یا اردو نام والے اشارے ریکارڈ کریں۔ پھر دوبارہ بنائیں دبائیں۔",
    # PSL chart tab
    "PSL Chart": "PSL چارٹ", "Rebuild from samples": "نمونوں سے دوبارہ بنائیں", "Use my own chart image...": "اپنی چارٹ تصویر استعمال کریں...",
    "Use generated chart": "بنایا گیا چارٹ استعمال کریں", "Save chart as PNG...": "چارٹ PNG میں محفوظ کریں...",
    "Showing your own chart image.": "آپ کی اپنی چارٹ تصویر دکھائی جا رہی ہے۔", "Choose a PSL chart image": "PSL چارٹ کی تصویر منتخب کریں",
    "That file is not a picture the app can open.": "یہ فائل ایسی تصویر نہیں جو ایپ کھول سکے۔", "Save chart as PNG": "چارٹ PNG میں محفوظ کریں",
    "No PSL signs yet. Import the PSL dataset (download_psl_dataset.py, then import_dataset.py) or record signs named PSL ... or in Urdu in the Train tab, then press Rebuild from samples.":
        "ابھی کوئی PSL اشارے نہیں۔ PSL ڈیٹاسیٹ درآمد کریں (download_psl_dataset.py، پھر import_dataset.py) یا تربیت کے ٹیب میں PSL ... یا اردو نام والے اشارے ریکارڈ کریں، پھر نمونوں سے دوبارہ بنائیں دبائیں۔",
    # Urdu-feature messages
    "No Urdu voice found. Install one in Windows (Settings → Time & language → Speech), or run: pip install edge-tts":
        "کوئی اردو آواز نہیں ملی۔ Windows میں اردو آواز شامل کریں (Settings ← Time & language ← Speech)، یا چلائیں: pip install edge-tts",
    "Restart the app to change the interface language.": "انٹرفیس کی زبان بدلنے کے لیے ایپ دوبارہ کھولیں۔",
    "Restart now?": "ابھی دوبارہ کھولیں؟",
    # database validation / sign-in errors (shown as they are raised)
    "Wrong username or password.": "صارف نام یا پاس ورڈ غلط ہے۔",
    "Enter your username (or email) and password.": "اپنا صارف نام (یا ای میل) اور پاس ورڈ لکھیں۔",
    "This account has been deactivated. Please contact the Admin.": "یہ اکاؤنٹ غیر فعال کر دیا گیا ہے۔ براہِ کرم ایڈمن سے رابطہ کریں۔",
    "Your account is waiting for an Admin to verify it. Please try again later.": "آپ کا اکاؤنٹ ایڈمن کی تصدیق کا منتظر ہے۔ براہِ کرم بعد میں کوشش کریں۔",
    "The two passwords don't match.": "دونوں پاس ورڈ میل نہیں کھاتے۔", "That username is already taken.": "یہ صارف نام پہلے سے لیا جا چکا ہے۔",
    "An account with that email already exists.": "اس ای میل کا اکاؤنٹ پہلے سے موجود ہے۔",
    "Please enter a valid email address, e.g. name@example.com.": "براہِ کرم درست ای میل لکھیں، مثلاً name@example.com۔",
    "Your current password is not correct.": "آپ کا موجودہ پاس ورڈ درست نہیں۔",
    "The new password must be different from the current one.": "نیا پاس ورڈ موجودہ سے مختلف ہونا چاہیے۔",
    "The username or recovery code is not correct.": "صارف نام یا ریکوری کوڈ درست نہیں۔", "Your password is not correct.": "آپ کا پاس ورڈ درست نہیں۔",
    "Only an Admin can do this.": "یہ صرف ایڈمن کر سکتا ہے۔", "There must always be at least one Admin.": "کم از کم ایک ایڈمن ہمیشہ ہونا چاہیے۔",
    "You can't deactivate your own account.": "آپ اپنا اکاؤنٹ غیر فعال نہیں کر سکتے۔", "You don't have access to this patient.": "آپ کو اس مریض تک رسائی نہیں۔",
    "Only staff can add or edit patients.": "صرف عملہ مریض شامل یا تبدیل کر سکتا ہے۔", "Choose Child or Adult.": "بچہ یا بالغ منتخب کریں۔",
    "Date of birth can't be in the future.": "تاریخ پیدائش مستقبل کی نہیں ہو سکتی۔", "A child needs a parent or guardian name.": "بچے کے لیے والدین یا سرپرست کا نام ضروری ہے۔",
    "A note needs 2–2000 characters.": "نوٹ میں 2 سے 2000 حروف ہونے چاہییں۔",
    "Phone: 10–15 digits, e.g. 0300-1234567 or +92 300 1234567.": "فون: 10 سے 15 ہندسے، مثلاً 0300-1234567 یا 92 300 1234567+۔",
    "Username: 3–20 characters, start with a letter, then letters, numbers, _ or .": "صارف نام: 3 سے 20 حروف، شروع میں حرف، پھر حروف، ہندسے، _ یا .",
    "at least 8 characters": "کم از کم 8 حروف", "a letter": "ایک حرف", "a number": "ایک ہندسہ",
    "something different from the username": "صارف نام سے مختلف", "at most 128 characters": "زیادہ سے زیادہ 128 حروف",
}

# Long help texts, used directly by the app in Urdu mode
TRAIN_HELP = (
    "<b>ایپ کو اپنا ہاتھ سکھائیں</b> — اس سے پہچان کہیں زیادہ درست ہوتی ہے اور وہ حروف بھی شامل ہوتے ہیں جو اندرونی "
    "اصول نہیں جانتے (G, H, P, Q)۔<br>1۔ کیمرا شروع کریں۔ 2۔ حرف منتخب کریں اور <i>نمونے ریکارڈ کریں</i> دبائیں، پھر ریکارڈنگ کے دوران "
    "اشارہ برقرار رکھیں (تھوڑا ہلائیں)۔ 3۔ ہر حرف کے لیے دہرائیں (کم از کم {n} نمونے)۔ 4۔ <i>ماڈل کی تربیت</i> دبائیں۔ "
    "J اور Z میں حرکت ہوتی ہے، اس لیے ایک تصویر سے نہیں پہچانے جا سکتے۔<br>"
    "<b>اپنے اشارے:</b> نیچے نام لکھیں (انگریزی یا اردو، مثلاً STOP یا شکریہ) اور <i>اشارہ شامل کریں</i> دبائیں، پھر حرف کی طرح ریکارڈ کریں۔ "
    "ہر اشارے کے لیے ایک ساکن انداز رکھیں۔<br>"
    "<b>دو ہاتھوں والے اشارے</b> (مثلاً BOOK، MORE، HELP): ریکارڈنگ کے دوران <i>دونوں</i> ہاتھ نظر میں رکھیں۔ ایپ ریکارڈنگ شروع ہوتے وقت "
    "ہاتھوں کی تعداد دیکھتی ہے اور صرف اتنے ہاتھوں والی تصاویر رکھتی ہے۔ حروف ایک ہاتھ سے ریکارڈ اور ادا کریں۔<br>"
    "<b>معنی:</b> منتخب اشارے کو وہ الفاظ دیں جو وہ لکھے اور بولے، اور <i>معنی محفوظ کریں</i> دبائیں۔ "
    "<b>اردو معنی</b> اس وقت لکھا جاتا ہے جب لکھا جانے والا متن اردو ہو۔")
CHILD_BANNER = ("👶 <b>بچوں کا موڈ</b>: بڑے حروف، آسان اشارے اور ہر درست جواب پر ایک ستارہ۔ "
                "ہر {n} منٹ بعد تھوڑا وقفہ کریں۔")


# Changing messages: (English regex, Urdu template). Groups in {1}, {2}... are translated too.
PATTERNS = [
    (r"Camera (\d+)", "کیمرا {1}"),
    (r"✓ Signed in as (.+)", "✓ بطور {1} سائن ان"), (r"(\d+) files downloaded", "{1} فائلیں ڈاؤن لوڈ ہو گئیں"),
    (r"Imported (\d+) samples of (\d+) signs", "{2} اشاروں کے {1} نمونے درآمد ہو گئے"),
    (r"(.+) · PSL only", "{1} · صرف PSL"), (r"(.+) · ASL only", "{1} · صرف ASL"),
    (r"Drawn from your recorded samples: (\d+) letters and (\d+) words\. Each picture is the most typical recording of that sign\.",
     "آپ کے ریکارڈ شدہ نمونوں سے بنایا گیا: {1} حروف اور {2} الفاظ۔ ہر تصویر اس اشارے کی سب سے نمایاں ریکارڈنگ ہے۔"),
    (r"Letters in this game: (.+)", "اس کھیل کے حروف: {1}"),
    (r"Not seen for (\d+)\+ days", "{1}+ دن سے نہیں دیکھے گئے"),
    (r"Put an ASL alphabet image at:\n(.+)", "ASL حروف کی تصویر یہاں رکھیں:\n{1}"),
    (r"The app also makes an automatic backup each day \(last: (.+); the newest (\d+) are kept\)\. Keep a copy on a USB drive too\.",
     "ایپ ہر روز خودکار بیک اپ بھی بناتی ہے (آخری: {1}؛ نئے ترین {2} محفوظ رکھے جاتے ہیں)۔ ایک نقل USB ڈرائیو پر بھی رکھیں۔"),
    (r"(Left|Right|Unknown) \+ (Left|Right|Unknown)", "{1} + {2}"),
    (r"👤 (.+) · (Admin|Guardian|Therapist / Doctor / Teacher)\s*", "👤 {1} · {2}  "),
    (r"FPS: (.+)", "FPS: {1}"),
    (r"(Hands?): (.+?) \((\d+%)\)   •   Raw guess: (.+)", "{1}: {2} ({3})   •   خام اندازہ: {4}"),
    (r"Recogniser: (.+?)\s*", "پہچاننے والا: {1}   "),
    (r"(Your trained model|Standard model) \((\d+%) test accuracy\)( · one hand only, train again for two-hand signs)?",
     "{1} ({2} ٹیسٹ درستگی){3}"),
    (r" · one hand only, train again for two-hand signs", " · صرف ایک ہاتھ، دو ہاتھوں کے اشاروں کے لیے دوبارہ تربیت دیں"),
    (r"(.+) · one hand only, train again for two-hand signs", "{1} · صرف ایک ہاتھ، دو ہاتھوں کے اشاروں کے لیے دوبارہ تربیت دیں"),
    (r"I see: (.+)", "مجھے دکھ رہا ہے: {1}"),
    (r"Score (\d+)   •   Streak (\d+)   •   Skipped (\d+)", "اسکور {1}   •   تسلسل {2}   •   چھوڑے {3}"),
    (r"That looked like (.+) — try again", "یہ {1} جیسا لگا — دوبارہ کوشش کریں"),
    (r"Get ready to sign (.+)\.\.\.  (\d+)", "{1} کا اشارہ کرنے کے لیے تیار ہو جائیں...  {2}"),
    (r"Recording (.+): hold the sign \(one or both hands\), move it a little", "{1} ریکارڈ ہو رہا ہے: اشارہ برقرار رکھیں (ایک یا دونوں ہاتھ)، تھوڑا ہلائیں"),
    (r"Recording (.+) with (one hand|both hands): keep (one hand|both hands) in view \((\d+)/(\d+)\)", "{1} ({2}) ریکارڈ ہو رہا ہے: {3} نظر میں رکھیں ({4}/{5})"),
    (r"Recording (.+) with (one hand|both hands): (\d+)/(\d+)", "{1} ({2}) ریکارڈ ہو رہا ہے: {3}/{4}"),
    (r"✓ Saved (\d+) samples of (.+)", "✓ {2} کے {1} نمونے محفوظ ہو گئے"),
    (r"Added (.+) — now press Record samples", "{1} شامل ہو گیا — اب نمونے ریکارڈ کریں دبائیں"),
    (r"(.+) now types and says: (.+)", "{1} اب لکھے اور بولے گا: {2}"),
    (r"(.+) types its own name again", "{1} دوبارہ اپنا نام لکھے گا"),
    (r"(.+) now types in Urdu: (.+)", "{1} اب اردو میں لکھے گا: {2}"),
    (r"(\d+) sign\(s\) have enough samples\.(.*)", "{1} اشاروں کے کافی نمونے ہیں۔{2}"),
    (r" Current model: (\d+%) test accuracy on (\d+) signs\.", " موجودہ ماڈل: {2} اشاروں پر {1} ٹیسٹ درستگی۔"),
    (r"Delete all samples of (.+)\?", "{1} کے تمام نمونے مٹا دیں؟"),
    (r"(.+) is a control gesture and can't have a meaning\.", "{1} ایک کنٹرول اشارہ ہے، اس کا معنی نہیں رکھا جا سکتا۔"),
    (r"Saved to (.+)", "یہاں محفوظ ہوا: {1}"), (r"Saved to:\n(.+)", "یہاں محفوظ ہوا:\n{1}"),
    (r"Screenshot saved: (.+)", "اسکرین شاٹ محفوظ: {1}"), (r"Recording to (.+)", "ریکارڈنگ جاری: {1}"),
    (r"Recording saved: (.+)", "ریکارڈنگ محفوظ: {1}"), (r"(\d+) frames", "{1} فریم"),
    (r"Session started for (.+): signs and practice are being saved", "{1} کا سیشن شروع: اشارے اور مشق محفوظ ہو رہے ہیں"),
    (r"Session for (.+) saved\. See it in the Dashboard\.", "{1} کا سیشن محفوظ ہو گیا۔ اسے ڈیش بورڈ میں دیکھیں۔"),
    (r"  ● Recording: (.+) \((.+)\)  (\d+:\d+)", "  ● ریکارڈنگ: {1} ({2})  {3}"),
    (r"(.+)  \((Child|Adult)\)", "{1}  ({2})"),
    (r"(\d+) patient\(s\)", "{1} مریض"), (r"⏳ (\d+) account\(s\) waiting for verification", "⏳ {1} اکاؤنٹس تصدیق کے منتظر"),
    (r"(\d+) minutes so far: time for a short break", "اب تک {1} منٹ: تھوڑے وقفے کا وقت"),
    (r"Keep me signed in on this PC for (\d+) days", "اس کمپیوٹر پر {1} دن تک سائن ان رہنے دیں"),
    (r"(.+) — Sign in", "{1} — سائن ان"),
    (r"Wrong username or password\. (\d+) attempt\(s\) left before the account locks\.", "صارف نام یا پاس ورڈ غلط ہے۔ اکاؤنٹ بند ہونے سے پہلے {1} کوششیں باقی ہیں۔"),
    (r"Too many wrong passwords\. Your account is locked for (\d+) minutes\.", "بہت زیادہ غلط پاس ورڈ۔ آپ کا اکاؤنٹ {1} منٹ کے لیے بند ہے۔"),
    (r"Too many wrong passwords\. Try again in (\d+) minute\(s\)(.*)", "بہت زیادہ غلط پاس ورڈ۔ {1} منٹ بعد دوبارہ کوشش کریں"),
    (r"Password needs (.+)\.", "پاس ورڈ میں ضروری ہے: {1}۔"),
    (r"!You were signed out after (\d+) minutes without activity\.", "!{1} منٹ تک کوئی سرگرمی نہ ہونے پر آپ سائن آؤٹ ہو گئے۔"),
    (r"Audit log exported: (.+)", "آڈٹ لاگ برآمد: {1}"), (r"Backup failed: (.+)", "بیک اپ ناکام: {1}"), (r"Restore failed: (.+)", "بحالی ناکام: {1}"),
    (r"Progress report - (.+)", "پیش رفت کی رپورٹ - {1}"),
    (r"Training on (\d+) samples \.\.\.", "{1} نمونوں پر تربیت..."),
    (r"(\d+)  \(both hands\)", "{1}  (دونوں ہاتھ)"), (r"(\d+)  \((\d+) with both hands\)", "{1}  ({2} دونوں ہاتھوں سے)"),
    (r"Use 2–24 characters: (.+)", "2 سے 24 حروف استعمال کریں: انگریزی یا اردو حروف، ہندسے، خالی جگہ، ' یا -"),
    (r"\"(.+)\" is a reserved name\. Please choose another one\.", "\"{1}\" مخصوص نام ہے۔ براہِ کرم کوئی اور نام چنیں۔"),
]
_PATTERNS = [(re.compile("^" + p + "$", re.S), t) for p, t in PATTERNS]
for _k, _v in list(UI.items()):   # "Save to file..." also matches when the dots are split off
    _bare = _k.rstrip(".…:")
    if _bare != _k and _bare not in UI:
        UI[_bare] = _v.rstrip(".…:۔")
_SPLIT = re.compile(r"^(\s*[^\w\s<\"(—–\-]*\s*)(\S.*?)([\s.:?!…]*(?:\s[^\w\s<>]+)?\s*)$", re.S)
_TAG = re.compile(r"(<[^>]+>)")


def _core(text: str) -> Optional[str]:
    if text in UI:
        return UI[text]
    for rx, template in _PATTERNS:
        m = rx.match(text)
        if m:
            out = template
            for i, g in enumerate(m.groups(), 1):
                out = out.replace("{%d}" % i, tr(g) if g else "")
            return out
    return None


def tr(text) -> str:
    """Translate one piece of interface text (returns it unchanged in English mode or if unknown)."""
    if LANG != "ur" or not isinstance(text, str) or not text.strip():
        return text
    if text in UI:
        return UI[text]
    if is_urdu(text):
        return text
    found = _core(text)
    if found is not None:
        return found
    m = _SPLIT.match(text)        # keep leading emoji/symbols and trailing punctuation
    if m:
        head, core, tail = m.groups()
        found = _core(core)
        if found is not None:
            tail = tail.replace("...", "\0").replace(".", "۔").replace("?", "؟").replace("\0", "...")
            return head + found + tail
    if "<" in text and ">" in text:   # rich text: translate the words between tags
        parts = _TAG.split(text)
        changed = [p if p.startswith("<") else (tr(p) if p.strip() else p) for p in parts]
        return "".join(changed)
    return text


# ---------------------------------------------------------------------------
# Install into a running QApplication
# ---------------------------------------------------------------------------
def urdu_font_family(nastaliq: bool = False) -> str:
    from PySide6.QtGui import QFontDatabase
    families = set(QFontDatabase.families())
    wanted = (["Jameel Noori Nastaleeq", "Urdu Typesetting", "Noto Nastaliq Urdu"] if nastaliq else []) + \
             ["Segoe UI", "Noto Naskh Arabic", "Tahoma", "Arial"]
    return next((f for f in wanted if f in families), "")


def install(app, language: str) -> None:
    """Call once, before any window is created."""
    global LANG
    LANG = language
    if LANG != "ur":
        return
    from PySide6.QtCore import QEvent, QObject, Qt
    from PySide6.QtWidgets import (QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QMenu,
                                   QMessageBox, QPlainTextEdit, QProgressBar, QStatusBar, QTabBar,
                                   QTabWidget, QTableWidget, QWidget, QFileDialog)
    from PySide6.QtGui import QAction, QFont

    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    family = urdu_font_family()
    if family:
        f = QFont(app.font())
        f.setFamily(family)
        f.setPointSizeF(max(app.font().pointSizeF(), 9.0) + 1)
        app.setFont(f)

    def wrap(cls, name, *arg_index):
        original = getattr(cls, name)

        def patched(self, *args, **kwargs):
            args = list(args)
            for i in arg_index:
                if i < len(args) and isinstance(args[i], str):
                    args[i] = tr(args[i])
            return original(self, *args, **kwargs)
        setattr(cls, name, patched)

    wrap(QLabel, "setText", 0)
    wrap(QAbstractButton, "setText", 0)
    wrap(QAbstractButton, "setToolTip", 0)
    wrap(QGroupBox, "setTitle", 0)
    wrap(QLineEdit, "setPlaceholderText", 0)
    wrap(QPlainTextEdit, "setPlaceholderText", 0)
    wrap(QWidget, "setToolTip", 0)
    wrap(QWidget, "setWindowTitle", 0)
    wrap(QStatusBar, "showMessage", 0)
    wrap(QTabWidget, "addTab", 1)
    wrap(QTabWidget, "insertTab", 2)
    wrap(QTabWidget, "setTabText", 1)
    wrap(QProgressBar, "setFormat", 0)
    wrap(QAction, "setText", 0)
    from PySide6.QtWidgets import QSpinBox
    wrap(QSpinBox, "setSuffix", 0)
    wrap(QSpinBox, "setPrefix", 0)

    original_set_headers = QTableWidget.setHorizontalHeaderLabels
    QTableWidget.setHorizontalHeaderLabels = lambda self, labels: original_set_headers(self, [tr(x) for x in labels])
    original_set_item = QTableWidget.setItem

    def set_item(self, row, col, item):
        if item is not None and item.text() and not self.property("_ur_raw"):
            item.setText(tr(item.text()))
        return original_set_item(self, row, col, item)
    QTableWidget.setItem = set_item

    original_add_item = QComboBox.addItem

    def add_item(self, *args):
        # only items with their own data are translated: combos read back by their text keep English
        if len(args) >= 2 and isinstance(args[0], str) and args[1] is not None:
            args = (tr(args[0]),) + args[1:]
        return original_add_item(self, *args)
    QComboBox.addItem = add_item

    buttons = {QMessageBox.StandardButton.Ok: "OK", QMessageBox.StandardButton.Yes: "Yes", QMessageBox.StandardButton.No: "No",
               QMessageBox.StandardButton.Cancel: "Cancel", QMessageBox.StandardButton.Save: "Save",
               QMessageBox.StandardButton.Open: "Open", QMessageBox.StandardButton.Close: "Close",
               QMessageBox.StandardButton.Discard: "Discard", QMessageBox.StandardButton.Retry: "Retry"}

    def message(icon, default_buttons):
        def show(parent, title, text, buttons_=default_buttons, default=QMessageBox.StandardButton.NoButton):
            box = QMessageBox(icon, tr(title), tr(text), buttons_, parent)
            if default != QMessageBox.StandardButton.NoButton:
                box.setDefaultButton(default)
            for b, word in buttons.items():
                btn = box.button(b)
                if btn is not None:
                    btn.setText(tr(word))
            return QMessageBox.StandardButton(box.exec())
        return staticmethod(show)

    ok, yes_no = QMessageBox.StandardButton.Ok, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
    QMessageBox.information = message(QMessageBox.Icon.Information, ok)
    QMessageBox.warning = message(QMessageBox.Icon.Warning, ok)
    QMessageBox.critical = message(QMessageBox.Icon.Critical, ok)
    QMessageBox.question = message(QMessageBox.Icon.Question, yes_no)   # same default as Qt: Yes and No
    for name in ("getSaveFileName", "getOpenFileName", "getExistingDirectory"):
        original = getattr(QFileDialog, name)
        setattr(QFileDialog, name, staticmethod(
            lambda parent=None, caption="", *a, _o=original, **k: _o(parent, tr(caption), *a, **k)))

    class Translator(QObject):
        """Translates text set in constructors (QLabel("..."), QPushButton("...")) when a widget first shows."""
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and not obj.property("_ur_done"):
                obj.setProperty("_ur_done", True)
                translate_widget(obj)
            return False

    def translate_widget(w):
        try:
            if w.isWindow() and w.windowTitle():
                w.setWindowTitle(w.windowTitle())          # patched setter translates
            if w.toolTip():
                w.setToolTip(w.toolTip())
            if isinstance(w, (QLabel, QAbstractButton)) and w.text():
                w.setText(w.text())
            if isinstance(w, QGroupBox) and w.title():
                w.setTitle(w.title())
            if isinstance(w, (QLineEdit, QPlainTextEdit)) and w.placeholderText():
                w.setPlaceholderText(w.placeholderText())
            if isinstance(w, QTabBar):
                for i in range(w.count()):
                    w.setTabText(i, tr(w.tabText(i)))
            if isinstance(w, QComboBox):
                for i in range(w.count()):
                    if w.itemData(i) is not None:
                        w.setItemText(i, tr(w.itemText(i)))
            if isinstance(w, QTableWidget):
                for c in range(w.columnCount()):
                    h = w.horizontalHeaderItem(c)
                    if h is not None:
                        h.setText(tr(h.text()))
            from PySide6.QtWidgets import QSpinBox
            if isinstance(w, QSpinBox) and w.suffix():
                w.setSuffix(w.suffix())
            if isinstance(w, QMenu):
                for a in w.actions():
                    a.setText(a.text())
        except RuntimeError:
            pass   # widget already deleted

    app._urdu_translator = Translator(app)
    app.installEventFilter(app._urdu_translator)


# ---------------------------------------------------------------------------
# 2. Output text: Urdu words for signs
# ---------------------------------------------------------------------------
URDU_WORDS: Dict[str, str] = {
    # common words (English names used in the Train tab)
    "HELLO": "السلام علیکم", "HI": "سلام", "GOODBYE": "خدا حافظ", "BYE": "خدا حافظ", "THANK YOU": "شکریہ", "THANKS": "شکریہ",
    "PLEASE": "براہِ مہربانی", "SORRY": "معاف کیجیے", "YES": "ہاں", "NO": "نہیں", "OK": "ٹھیک ہے", "GOOD": "اچھا", "BAD": "برا",
    "HELP": "مدد", "STOP": "رکو", "WAIT": "انتظار کریں", "COME": "آؤ", "GO": "جاؤ", "MORE": "اور", "AGAIN": "دوبارہ",
    "WATER": "پانی", "FOOD": "کھانا", "EAT": "کھانا", "DRINK": "پینا", "MILK": "دودھ", "BOOK": "کتاب", "SCHOOL": "اسکول",
    "HOME": "گھر", "HOUSE": "گھر", "MOTHER": "امی", "MOM": "امی", "FATHER": "ابو", "DAD": "ابو", "BROTHER": "بھائی",
    "SISTER": "بہن", "FRIEND": "دوست", "FAMILY": "خاندان", "TEACHER": "استاد", "DOCTOR": "ڈاکٹر", "PAIN": "درد", "SICK": "بیمار",
    "MEDICINE": "دوا", "HOSPITAL": "ہسپتال", "BATHROOM": "غسل خانہ", "TOILET": "بیت الخلا", "SLEEP": "سونا", "PLAY": "کھیلنا",
    "LOVE": "محبت", "HAPPY": "خوش", "SAD": "اداس", "ANGRY": "ناراض", "HUNGRY": "بھوک", "THIRSTY": "پیاس", "TIRED": "تھکا ہوا",
    "NAME": "نام", "WHAT": "کیا", "WHERE": "کہاں", "WHEN": "کب", "WHO": "کون", "WHY": "کیوں", "HOW": "کیسے",
    "ME": "میں", "YOU": "آپ", "WE": "ہم", "MY": "میرا", "YOUR": "آپ کا", "TODAY": "آج", "TOMORROW": "کل",
    "NOW": "ابھی", "FINISH": "ختم", "UNDERSTAND": "سمجھنا", "KNOW": "جاننا", "LEARN": "سیکھنا", "WORK": "کام", "MONEY": "پیسے",
    "PEACE": "امن", "PAKISTAN": "پاکستان", "WELCOME": "خوش آمدید", "GOOD MORNING": "صبح بخیر", "GOOD NIGHT": "شب بخیر",
    "I LOVE YOU": "میں آپ سے محبت کرتا ہوں", "HOW ARE YOU": "آپ کیسے ہیں",
    # romanised Urdu words (as PSL datasets often name them)
    "SALAM": "سلام", "ASSALAM O ALAIKUM": "السلام علیکم", "ASSALAMUALAIKUM": "السلام علیکم", "AOA": "السلام علیکم",
    "KHUDA HAFIZ": "خدا حافظ", "ALLAH HAFIZ": "اللہ حافظ", "SHUKRIYA": "شکریہ", "MEHERBANI": "مہربانی", "HAAN": "ہاں", "HAN": "ہاں",
    "NAHI": "نہیں", "NAHIN": "نہیں", "ACHA": "اچھا", "ACHHA": "اچھا", "BURA": "برا", "MADAD": "مدد", "RUKO": "رکو", "AAO": "آؤ",
    "JAO": "جاؤ", "PANI": "پانی", "KHANA": "کھانا", "DOODH": "دودھ", "KITAB": "کتاب", "GHAR": "گھر", "AMMI": "امی", "AMMA": "اماں",
    "ABBU": "ابو", "ABBA": "ابا", "BHAI": "بھائی", "BEHAN": "بہن", "DOST": "دوست", "USTAD": "استاد", "DARD": "درد", "DAWAI": "دوائی",
    "MAAF": "معاف", "MAAF KIJIYE": "معاف کیجیے", "MUHABBAT": "محبت", "KHUSH": "خوش", "NAAM": "نام", "KYA": "کیا", "KAHAN": "کہاں",
    "KAB": "کب", "KAUN": "کون", "KYUN": "کیوں", "KAISE": "کیسے", "MAIN": "میں", "AAP": "آپ", "HUM": "ہم", "AAJ": "آج", "KAL": "کل",
    "SCHOOL": "اسکول", "SUBAH BAKHAIR": "صبح بخیر", "SHAB BAKHAIR": "شب بخیر", "KHUSH AMDEED": "خوش آمدید",
    # PSL / Urdu alphabet (common spellings)
    "ALIF": "ا", "ALIF MADD": "آ", "BAY": "ب", "BE": "ب", "PAY": "پ", "PE": "پ", "TAY": "ت", "TE": "ت", "TTAY": "ٹ", "TTE": "ٹ",
    "SAY": "ث", "SE": "ث", "JEEM": "ج", "JIM": "ج", "CHAY": "چ", "CHE": "چ", "BARI HAY": "ح", "HAY": "ح", "KHAY": "خ", "KHE": "خ",
    "DAL": "د", "DAAL": "د", "DDAL": "ڈ", "DDAAL": "ڈ", "ZAL": "ذ", "ZAAL": "ذ", "RAY": "ر", "RE": "ر", "RRAY": "ڑ", "RRE": "ڑ",
    "ZAY": "ز", "ZE": "ز", "ZHAY": "ژ", "ZHE": "ژ", "SEEN": "س", "SIN": "س", "SHEEN": "ش", "SHIN": "ش", "SUAD": "ص", "SWAD": "ص",
    "ZUAD": "ض", "ZWAD": "ض", "TOAY": "ط", "TOE": "ط", "ZOAY": "ظ", "ZOE": "ظ", "AIN": "ع", "GHAIN": "غ", "FAY": "ف", "FE": "ف",
    "QAF": "ق", "KAF": "ک", "GAF": "گ", "LAM": "ل", "MEEM": "م", "MIM": "م", "NOON": "ن", "NUN": "ن", "NOON GHUNNA": "ں",
    "WAO": "و", "WAW": "و", "CHOTI HAY": "ہ", "DO CHASHMI HAY": "ھ", "HAMZA": "ء", "CHOTI YAY": "ی", "CHOTI YE": "ی",
    "BARI YAY": "ے", "BARI YE": "ے",
}


def urdu_for(sign: str, user_meanings=None) -> Optional[str]:
    """The Urdu text a sign types: your own Urdu meaning first, then the built-in list.
    Signs named in Urdu type their own name."""
    if user_meanings is not None:
        own = user_meanings.get(sign)
        if own:
            return own
    if is_urdu(sign):
        return re.sub(r"^PSL\s+", "", sign)
    key = " ".join(sign.upper().replace("_", " ").replace("-", " ").split())
    if key.startswith("PSL "):
        key = key[4:]
    return URDU_WORDS.get(key)


# ---------------------------------------------------------------------------
# 3. Urdu speech
# ---------------------------------------------------------------------------
def _windows_urdu_voice() -> Optional[str]:
    if not sys.platform.startswith("win"):
        return None
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer)"
             ".GetInstalledVoices() | % { $_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture.Name }"],
            capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in out.stdout.splitlines():
            name, _, culture = line.partition("|")
            if culture.lower().startswith("ur"):
                return name.strip()
    except Exception:
        pass
    return None


_voice_cache: Dict[str, Optional[str]] = {}


def speak_urdu(text: str, voice: str = "ur-PK-UzmaNeural") -> Optional[str]:
    """Speak Urdu text (blocking: call from the speech thread). Returns None if it spoke, otherwise
    a message explaining why it couldn't."""
    text = text.strip()
    if not text:
        return None
    if "win" not in _voice_cache:
        _voice_cache["win"] = _windows_urdu_voice()
    win_voice = _voice_cache["win"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if win_voice:
        tmp = os.path.join(tempfile.gettempdir(), "signlang_urdu_say.txt")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.SelectVoice('{win_voice}'); $s.Speak([IO.File]::ReadAllText('{tmp}',[Text.Encoding]::UTF8))"],
                       check=False, creationflags=flags)
        return None
    try:
        import asyncio
        import edge_tts
    except ImportError:
        return "No Urdu voice found. Install one in Windows (Settings → Time & language → Speech), or run: pip install edge-tts"
    mp3 = os.path.join(tempfile.gettempdir(), "signlang_urdu_say.mp3")
    try:
        asyncio.run(edge_tts.Communicate(text, voice).save(mp3))
    except Exception as exc:
        return f"Urdu voice needs internet ({exc.__class__.__name__})."
    if sys.platform.startswith("win"):
        uri = "file:///" + mp3.replace("\\", "/")
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Add-Type -AssemblyName presentationCore; $p=New-Object System.Windows.Media.MediaPlayer; "
                        f"$p.Open([uri]'{uri}'); $p.Play(); Start-Sleep -Milliseconds 400; "
                        "while(-not $p.NaturalDuration.HasTimeSpan){Start-Sleep -Milliseconds 100}; "
                        "Start-Sleep -Milliseconds ([int]$p.NaturalDuration.TimeSpan.TotalMilliseconds); $p.Close()"],
                       check=False, creationflags=flags)
    else:
        for player in (["afplay", mp3], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", mp3], ["mpg123", "-q", mp3]):
            try:
                subprocess.run(player, check=False)
                break
            except FileNotFoundError:
                continue
    return None


class UrduMeaningStore:
    """Your own Urdu text for signs (data/meanings_ur.json), e.g. STOP -> رکو."""

    def __init__(self, path: str):
        self.path = path
        try:
            with open(path, encoding="utf-8") as f:
                self._data = {str(k): str(v) for k, v in json.load(f).items() if str(v).strip()}
        except (OSError, ValueError):
            self._data = {}

    def get(self, sign: str) -> Optional[str]:
        return self._data.get(sign)

    def set(self, sign: str, text: str) -> None:
        text = " ".join(text.split())
        if text:
            self._data[sign] = text
        else:
            self._data.pop(sign, None)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def remove(self, sign: str) -> None:
        if self._data.pop(sign, None) is not None:
            self.set(sign, "")
