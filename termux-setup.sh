#!/data/data/com.termux/files/usr/bin/bash
# ============================================================
#  FaceSwapOffline — راه‌اندازی با یک دستور (Termux)
#  - ریپوی خصوصی GitHub را می‌سازد (اگر باشد، با تأیید شما حذف می‌کند)
#  - امضای شخصی شما را تعاملی می‌سازد (نام و رمز دلخواهِ خودتان)
#  - کلید را به Secrets ریپو وصل می‌کند (کلید هرگز وارد ریپو نمی‌شود)
#  - کل پروژه را push می‌کند؛ CI خودش APK امضاشده را Build و Release می‌کند
# ============================================================
set -e
cd "$(dirname "$0")"

REPO="FaceSwapOffline"

c_red() { printf '\033[1;31m%s\033[0m\n' "$*"; }
c_grn() { printf '\033[1;32m%s\033[0m\n' "$*"; }
c_ylw() { printf '\033[1;33m%s\033[0m\n' "$*"; }

echo "=================================================="
echo "     FaceSwapOffline — راه‌اندازی با یک دستور"
echo "=================================================="

# ---------- 0) پیش‌نیازها (همه idempotent هستند) ----------
for p in git gh unzip python python-cryptography; do
  command -v "$p" >/dev/null 2>&1 || pkg install -y "$p" >/dev/null 2>&1 || true
done
command -v git   >/dev/null 2>&1 || { c_red "git نصب نیست. دستی: pkg install git";  exit 1; }
command -v gh    >/dev/null 2>&1 || { c_red "gh نصب نیست.  دستی: pkg install gh";   exit 1; }
command -v unzip >/dev/null 2>&1 || { c_red "unzip نصب نیست. دستی: pkg install unzip"; exit 1; }
python -c "import cryptography" >/dev/null 2>&1 || pkg install -y python-cryptography >/dev/null 2>&1 || true

# ---------- 1) ورود به GitHub (فقط بار اول) ----------
if ! gh auth status >/dev/null 2>&1; then
  c_ylw "ورود به GitHub لازم است (یک بار): یک کد نشان داده می‌شود؛ در مرورگر بازش کنید."
  gh auth login -h github.com -p https -w
fi
gh auth status >/dev/null
gh auth setup-git >/dev/null 2>&1 || true
OWNER="$(gh api user -q .login)"
c_grn "حساب گیت‌هاب: $OWNER"

# ---------- 2) هویت git ----------
[ -n "$(git config --global user.name)" ]  || git config --global user.name  "$OWNER"
[ -n "$(git config --global user.email)" ] || git config --global user.email "$OWNER@users.noreply.github.com"

# ---------- 3) ریپوی موجود؟ ----------
if gh repo view "$OWNER/$REPO" >/dev/null 2>&1; then
  c_ylw "ریپوی $OWNER/$REPO از قبل وجود دارد."
  read -r -p "حذف و ساخت دوباره؟ [y/N] " ANS
  case "${ANS:-n}" in
    y|Y) ;;
    *) c_red "تأیید ندادید؛ ادامه ممکن نیست."; exit 1 ;;
  esac
  if ! gh repo delete "$OWNER/$REPO" --yes >/dev/null 2>&1; then
    c_ylw "توکن دسترسی delete_repo ندارد — اضافه‌اش می‌کنیم (یک کد دستگاه):"
    gh auth refresh -h github.com -s delete_repo
    gh repo delete "$OWNER/$REPO" --yes
  fi
  c_grn "ریپوی قدیمی حذف شد."
fi

# ---------- 4) امضای شخصی (تعاملی) ----------
echo
echo "---- امضای شخصی شما (کلید امضای APK) ----"
read -r -p "نام امضا (نام خودتان یا برند): " SIGN_NAME
SIGN_NAME="${SIGN_NAME:-$OWNER}"
read -r -p "نام کلید (alias) [پیش‌فرض: $SIGN_NAME]: " KEY_ALIAS
KEY_ALIAS="${KEY_ALIAS:-$SIGN_NAME}"
while true; do
  read -s -r -p "رمز (حداقل ۶ کاراکتر): " PASS1; echo
  read -s -r -p "تکرار رمز: " PASS2; echo
  if [ "$PASS1" = "$PASS2" ] && [ "${#PASS1}" -ge 6 ]; then break; fi
  c_red "رمزها یکی نیستند یا کوتاه‌اند؛ دوباره."
done

# ---------- 5) ساخت keystore (PKCS12) ----------
KS="$PWD/release.p12"
rm -f "$KS"
gen_ok=0
if KS_ALIAS="$KEY_ALIAS" KS_ORG="$SIGN_NAME" KS_OUT="$KS" KS_PASS="$PASS1" python - <<'PYEOF'
import os, datetime
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import pkcs12

alias = os.environ["KS_ALIAS"]
org   = os.environ["KS_ORG"]
out   = os.environ["KS_OUT"]
pw    = os.environ["KS_PASS"].encode()

key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
name = x509.Name([
    x509.NameAttribute(NameOID.COMMON_NAME, alias),
    x509.NameAttribute(NameOID.ORGANIZATION_NAME, org),
    x509.NameAttribute(NameOID.COUNTRY_NAME, "IR"),
])
now = datetime.datetime.now(datetime.timezone.utc)
cert = (x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=10000))
        .sign(key, hashes.SHA256()))
data = pkcs12.serialize_key_and_certificates(
    name=alias.encode(), key=key, cert=cert, cas=None,
    encryption_algorithm=serialization.BestAvailableEncryption(pw))
open(out, "wb").write(data)
print("KEYGEN_OK")
PYEOF
then
  gen_ok=1
else
  if command -v keytool >/dev/null 2>&1; then
    keytool -genkeypair -keystore "$KS" -storetype PKCS12 -alias "$KEY_ALIAS" \
      -keyalg RSA -keysize 2048 -validity 10000 \
      -storepass "$PASS1" -keypass "$PASS1" \
      -dname "CN=$KEY_ALIAS, O=$SIGN_NAME, C=IR" >/dev/null 2>&1 && gen_ok=1
  fi
fi
if [ "$gen_ok" = "0" ]; then
  c_ylw "در حال نصب openjdk-17 برای keytool (چند دقیقه)..."
  pkg install -y openjdk-17 >/dev/null
  keytool -genkeypair -keystore "$KS" -storetype PKCS12 -alias "$KEY_ALIAS" \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass "$PASS1" -keypass "$PASS1" \
    -dname "CN=$KEY_ALIAS, O=$SIGN_NAME, C=IR" >/dev/null 2>&1 && gen_ok=1
fi
if [ "$gen_ok" = "0" ] || [ ! -s "$KS" ]; then
  c_red "ساخت keystore ناموفق بود!"
  exit 1
fi

# ---------- 5b) راستی‌آزمایی کلید ----------
if KS="$KS" KS_PASS="$PASS1" python - <<'PYEOF' 2>/dev/null
import os
from cryptography.hazmat.primitives.serialization import pkcs12
key, cert, _ = pkcs12.load_key_and_certificates(
    open(os.environ["KS"], "rb").read(), os.environ["KS_PASS"].encode())
assert key is not None and cert is not None
print("VERIFY_OK", cert.subject.rfc4514_string())
PYEOF
then
  c_grn "keystore ساخته و تأیید شد."
else
  if command -v keytool >/dev/null 2>&1 \
     && keytool -list -keystore "$KS" -storetype PKCS12 -storepass "$PASS1" >/dev/null 2>&1; then
    c_grn "keystore ساخته و تأیید شد (keytool)."
  else
    c_red "keystore ساخته شد ولی قابل خواندن نیست!"
    exit 1
  fi
fi

# ---------- 5c) نسخهٔ پشتیبان کلید (مهم!) ----------
BK="$HOME/signing-backup-$REPO"
mkdir -p "$BK"
cp "$KS" "$BK/release.p12"
chmod 600 "$BK/release.p12" 2>/dev/null || true

# ---------- 6) git ----------
[ -f .github/workflows/build.yml ] || {
  c_red ".github/workflows/build.yml پیدا نشد — فایل‌های مخفی هنگام unzip از دست رفته‌اند!"
  exit 1
}
git init -b main >/dev/null 2>&1 || { git init >/dev/null; git branch -M main; }
git add -A
if git ls-files --cached | grep -qE '\.(p12|keystore|jks)$'; then
  c_red "کلید امضا به git اضافه شده! به .gitignore نگاه کنید. ادامه نمی‌دهیم."
  exit 1
fi
git commit -qm "FaceSwapOffline v1.0.2" >/dev/null

# ---------- 7) ریپو + Secrets ----------
gh repo create "$REPO" --private >/dev/null
git remote remove origin >/dev/null 2>&1 || true
git remote add origin "https://github.com/$OWNER/$REPO.git"
base64 -w 0 "$KS" | gh secret set ANDROID_KEYSTORE_B64
printf '%s' "$PASS1"    | gh secret set ANDROID_KEYSTORE_PASSWORD
printf '%s' "$KEY_ALIAS" | gh secret set ANDROID_KEY_ALIAS
printf '%s' "$PASS1"    | gh secret set ANDROID_KEY_PASSWORD

# ---------- 8) push ----------
git push -u origin main

URL="https://github.com/$OWNER/$REPO"
echo
c_grn "پوش انجام شد! CI در حال بیلد است (~۴۰ تا ۷۰ دقیقه)."
echo "  - ریپو:      $URL"
echo "  - Actions:   $URL/actions"
echo "  - ریلیز APK: $URL/releases  ← فایل‌ها بعد از سبزشدن خودکار اینجا قرار می‌گیرند"
echo
c_ylw "⚠ نسخهٔ پشتیبان کلید امضا: $BK/release.p12"
c_ylw "⚠ این فایل و رمزش را جای مطمئنی ذخیره کنید؛ بدون آن آپدیت‌های بعدیِ همان امضا ممکن نیست!"
echo
read -r -p "بیلد را همین حالا زنده ببینیم؟ [Y/n] " W
case "${W:-y}" in
  n|N) echo "هر وقت خواستید: gh run watch" ;;
  *)   gh run watch || true ;;
esac
