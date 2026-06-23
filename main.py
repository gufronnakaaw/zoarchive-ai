from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

app = FastAPI()

model = joblib.load('chatbot2.pkl')

slang_dict = {
    "halo": "halo", "hai": "hai", "heyy": "hai", "heiii": "hai",
    "pagi": "selamat pagi", "pagii": "selamat pagi", "siang": "selamat siang",
    "sore": "selamat sore", "malem": "malam", "mlm": "malam",
    "min": "admin", "adminn": "admin", "bang": "kak", "bangg": "kak",
    "mas": "kak", "mba": "kak", "mbak": "kak", "kak": "kak",
    "bro": "kak", "sob": "kak", "gan": "kak", "om": "paman", "tante": "bibi",
    "gmn": "bagaimana", "bgmn": "bagaimana", "gimana": "bagaimana",
    "brp": "berapa", "brapa": "berapa", "gk": "tidak", "ga": "tidak",
    "gak": "tidak", "ngga": "tidak", "nggak": "tidak", "kaga": "tidak",
    "yg": "yang", "tu": "itu", "it": "itu", "apa": "apa", "ap": "apa",
    "apaan": "apa", "paan": "apa", "knp": "kenapa", "kenape": "kenapa",
    "sih": "", "dong": "", "kok": "", "deh": "", "ya": "", "nih": "",
    "tuh": "", "lho": "", "kan": "", "doang": "saja", "aja": "saja",
    "aj": "saja", "bwt": "buat", "buat": "buat", "utk": "untuk",
    "untk": "untuk", "krja": "kerja", "bekerja": "kerja", "beliin": "belikan",
    "beli": "beli", "dpt": "dapat", "dapet": "dapat", "dapetin": "mendapatkan",
    "kirimin": "kirimkan", "kirim": "kirim", "ngirim": "mengirim",
    "nunggu": "menunggu", "tungguin": "menunggu", "cek": "cek",
    "ngecek": "mengecek", "liat": "lihat", "ngeliat": "melihat",
    "lht": "lihat", "bayar": "bayar", "bayarin": "membayarkan",
    "transfer": "transfer", "transferan": "transfer", "nanya": "bertanya",
    "tanya": "tanya", "jawab": "jawab", "ngejawab": "menjawab",
    "order": "pesan", "nyoba": "mencoba", "coba": "coba", "diskonin": "diskon",
    "ongkir": "ongkos kirim", "ongkirr": "ongkos kirim", "ongshipping": "ongkos kirim",
    "resi": "nomor resi", "noresi": "nomor resi", "track": "lacak",
    "tracking": "lacak", "cod": "bayar di tempat", "qris": "QRIS",
    "dana": "DANA", "ovo": "OVO", "gopay": "GoPay", "spay": "ShopeePay",
    "bca": "BCA", "mandiri": "Mandiri", "bni": "BNI", "jne": "JNE",
    "jnt": "J&T", "sicepat": "SiCepat", "pos": "POS", "ready": "tersedia",
    "rdy": "tersedia", "stock": "stok", "stok": "stok", "kosong": "habis",
    "abis": "habis", "soldout": "habis", "gsm": "gramasi", "cotton": "katun",
    "katun": "katun", "polyster": "polyester", "premium": "premium",
    "adem": "sejuk", "nyaman": "nyaman", "enak": "nyaman", "mahal": "mahal",
    "murah": "murah", "tebel": "tebal", "tipis": "tipis", "panas": "panas",
    "bes": "besar", "gede": "besar", "cilik": "kecil", "kecil": "kecil",
    "sampe": "sampai", "nyampe": "sampai", "dtg": "datang", "dateng": "datang",
    "estimasi": "estimasi", "estimasisampe": "estimasi sampai", "kapan": "kapan",
    "cepet": "cepat", "lama": "lama", "hri": "hari", "hr": "hari",
    "hariini": "hari ini", "bsk": "besok", "lusa": "lusa", "minggudepan": "minggu depan",
    "skrg": "sekarang", "retur": "retur", "return": "retur", "tukar": "tukar",
    "ganti": "ganti", "refund": "refund", "uang kembali": "refund",
    "komplain": "komplain", "rusak": "rusak", "cacat": "cacat",
    "salah kirim": "salah kirim", "tidaksuai": "tidak sesuai", "size": "ukuran",
    "ukuran": "ukuran", "s": "S", "small": "S", "m": "M", "medium": "M",
    "l": "L", "large": "L", "xl": "XL", "xxl": "XXL", "allsize": "semua ukuran",
    "ld": "lingkar dada", "lingkar dada": "lingkar dada", "panjangbaju": "panjang baju",
    "lebar bahu": "lebar bahu", "promo": "promo", "diskon": "diskon",
    "potongan": "diskon", "voucher": "voucher", "kupon": "kupon",
    "cashback": "cashback", "hemat": "hemat", "gratisongkir": "gratis ongkos kirim",
    "freeshipping": "gratis ongkos kirim", "bajunya": "baju", "bajunyas": "baju",
    "kaosnya": "kaos", "kaosnyas": "kaos", "produknya": "produk",
    "produknyas": "produk", "harganya": "harga", "harganyas": "harga",
    "ongkis": "ongkos kirim", "ongkirny": "ongkos kirim", "resinya": "nomor resi",
    "resiis": "nomor resi", "statusny": "status", "ststus": "status"
}

# 3. NYALAIN SASTRAWI STEMMER
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# 4. FUNGSI CLEANING (PERSIS KAYAK DI JUPYTER)
def cleaned(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]','', text)
    words = text.split()
    words = [slang_dict[w] if w in slang_dict else w for w in words]
    text = stemmer.stem(' '.join(words))
    return text

class ChatInput(BaseModel):
    message: str

@app.post("/api/predict")
async def predict_intent(request: ChatInput):
    
    # 5. TERAPIN CLEANING KE PESAN CUSTOMER SEBELUM MASUK MODEL
    pesan_bersih = cleaned(request.message)
    print("PESAN BERSIH YANG MASUK MODEL:", pesan_bersih) # Buat ngecek di terminal
    
    # 6. PREDIKSI (Pakai Array 1D karena Scikit-Learn butuh format list/array)
    prediksi_array = model.predict([pesan_bersih])
    
    intent_hasil = prediksi_array[0]
    
    probabilitas = model.predict_proba([pesan_bersih]).max()
    
    if probabilitas < 0.40:
        intent_hasil = "unknown"
    
    return {
        "intent": intent_hasil,
        "confidence": probabilitas  # Mengambil probabilitas tertinggi
    }