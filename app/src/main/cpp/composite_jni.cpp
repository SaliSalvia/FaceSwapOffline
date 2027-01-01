// Tier-L composite engine for FaceSwapOffline.
//
// Faithful port of the validated Python reference composite
// (scripts/reference/ref_pipeline.py). Pipeline:
//   1. alpha = feather(mask)                       (sigma ~ faceH/24)
//   2. fake' = fake + (fake - blur(fake)) * unsharp
//   3. interior very-low-freq harmonization         (sigma ~ faceH/2.5, gain interiorLf)
//   4. boundary ring harmonization                  (sigma ~ faceH/8,   gain ringLf)
//   5. LAB a/b mean shift toward original           (alpha colorAbAlpha)
//   6. real micro-texture transfer (clipped highpass) + synthetic grain
//   7. out = fake * alpha + orig * (1 - alpha)
//
// Performance contracts for the Helio G100-Ultra CPU:
//   - morphology via O(n) sliding-window min/max (arbitrary kernel width)
//   - gaussian: direct taps only for small sigma; large sigma via a
//     down/up pyramid (visually identical, bounded cost)

#include <jni.h>
#include <android/log.h>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <vector>

#define LOG_TAG "fs_native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------------------------------------------------------------- blur ops --
void gaussianBlur(const std::vector<float>& src, std::vector<float>& dst,
                  int w, int h, float sigma) {
    if (sigma < 0.4f) {
        dst = src;
        return;
    }
    int r = clampi((int)std::ceil(sigma * 2.5f), 1, 20);
    int k = 2 * r + 1;
    std::vector<float> kern(k);
    float s2 = 2.0f * sigma * sigma;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        float d = i - r;
        kern[i] = std::exp(-(d * d) / s2);
        sum += kern[i];
    }
    for (int i = 0; i < k; i++) kern[i] /= sum;
    std::vector<float> tmp(w * h);
    for (int y = 0; y < h; y++) {
        const float* row = &src[y * w];
        float* out = &tmp[y * w];
        for (int x = 0; x < w; x++) {
            float acc = 0.0f;
            for (int i = -r; i <= r; i++) {
                int xx = clampi(x + i, 0, w - 1);
                acc += row[xx] * kern[i + r];
            }
            out[x] = acc;
        }
    }
    for (int x = 0; x < w; x++) {
        for (int y = 0; y < h; y++) {
            float acc = 0.0f;
            for (int i = -r; i <= r; i++) {
                int yy = clampi(y + i, 0, h - 1);
                acc += tmp[yy * w + x] * kern[i + r];
            }
            dst[y * w + x] = acc;
        }
    }
}

// large-sigma blur via box-down/gauss/box-up pyramid
void blurLarge(const std::vector<float>& src, std::vector<float>& dst,
               int w, int h, float sigma) {
    if (sigma < 5.0f) {
        gaussianBlur(src, dst, w, h, sigma);
        return;
    }
    int step = clampi((int)(sigma / 3.0f), 2, 256);
    int sw = w / step, sh = h / step;
    if (sw < 4 || sh < 4) {
        gaussianBlur(src, dst, w, h, std::min(sigma, 5.0f));
        return;
    }
    std::vector<float> small(sw * sh);
    for (int y = 0; y < sh; y++) {
        for (int x = 0; x < sw; x++) {
            float acc = 0.0f;
            int n = 0;
            int x0 = x * step, y0 = y * step;
            for (int dy = 0; dy < step; dy++) {
                int yy = clampi(y0 + dy, 0, h - 1);
                for (int dx = 0; dx < step; dx++) {
                    acc += src[yy * w + clampi(x0 + dx, 0, w - 1)];
                    n++;
                }
            }
            small[y * sw + x] = acc / n;
        }
    }
    std::vector<float> smallB(sw * sh);
    gaussianBlur(small, smallB, sw, sh, std::min(sigma / step, 8.0f));
    for (int y = 0; y < h; y++) {
        float fy = (float)y / step;
        int y0 = clampi((int)fy, 0, sh - 1);
        int y1 = clampi(y0 + 1, 0, sh - 1);
        float ty = fy - y0;
        for (int x = 0; x < w; x++) {
            float fx = (float)x / step;
            int x0 = clampi((int)fx, 0, sw - 1);
            int x1 = clampi(x0 + 1, 0, sw - 1);
            float tx = fx - x0;
            float v00 = smallB[y0 * sw + x0], v01 = smallB[y0 * sw + x1];
            float v10 = smallB[y1 * sw + x0], v11 = smallB[y1 * sw + x1];
            float a = v00 + (v01 - v00) * tx;
            float b = v10 + (v11 - v10) * tx;
            dst[y * w + x] = a + (b - a) * ty;
        }
    }
}

// -------------------------------------------------- O(n) sliding morphology --
// monotonic-deque min filter, separable (rows then columns)
void erodeBin(const std::vector<unsigned char>& src, std::vector<unsigned char>& dst,
              int w, int h, int k) {
    int r = std::max(1, k / 2);
    std::vector<unsigned char> tmp(w * h);
    std::deque<int> dq;
    for (int y = 0; y < h; y++) {
        const unsigned char* row = &src[y * w];
        unsigned char* out = &tmp[y * w];
        dq.clear();
        for (int x = 0; x < w; x++) {
            while (!dq.empty() && dq.front() < x - r) dq.pop_front();
            int xr = std::min(x + r, w - 1);
            while (!dq.empty() && row[dq.back()] >= row[xr]) dq.pop_back();
            dq.push_back(xr);
            out[x] = row[dq.front()];
        }
    }
    for (int x = 0; x < w; x++) {
        dq.clear();
        for (int y = 0; y < h; y++) {
            while (!dq.empty() && dq.front() < y - r) dq.pop_front();
            int yb = std::min(y + r, h - 1);
            while (!dq.empty() && tmp[dq.back() * w + x] >= tmp[yb * w + x]) dq.pop_back();
            dq.push_back(yb);
            dst[y * w + x] = tmp[dq.front() * w + x];
        }
    }
}

void dilateBin(const std::vector<unsigned char>& src, std::vector<unsigned char>& dst,
               int w, int h, int k) {
    int r = std::max(1, k / 2);
    std::vector<unsigned char> tmp(w * h);
    std::deque<int> dq;
    for (int y = 0; y < h; y++) {
        const unsigned char* row = &src[y * w];
        unsigned char* out = &tmp[y * w];
        dq.clear();
        for (int x = 0; x < w; x++) {
            while (!dq.empty() && dq.front() < x - r) dq.pop_front();
            int xr = std::min(x + r, w - 1);
            while (!dq.empty() && row[dq.back()] <= row[xr]) dq.pop_back();
            dq.push_back(xr);
            out[x] = row[dq.front()];
        }
    }
    for (int x = 0; x < w; x++) {
        dq.clear();
        for (int y = 0; y < h; y++) {
            while (!dq.empty() && dq.front() < y - r) dq.pop_front();
            int yb = std::min(y + r, h - 1);
            while (!dq.empty() && tmp[dq.back() * w + x] <= tmp[yb * w + x]) dq.pop_back();
            dq.push_back(yb);
            dst[y * w + x] = tmp[dq.front() * w + x];
        }
    }
}

// -------------------------------------------------------------------- LAB --
inline void rgb2lab(float r, float g, float b, float* L, float* A, float* B) {
    auto f_ = [](float c) {
        c /= 255.0f;
        return c > 0.04045f ? std::pow((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f;
    };
    float rf = f_(r), gf = f_(g), bf = f_(b);
    float x = rf * 0.4360f + gf * 0.3851f + bf * 0.1431f;
    float y = rf * 0.2225f + gf * 0.7169f + bf * 0.0609f;
    float z = rf * 0.0139f + gf * 0.0971f + bf * 0.7142f;
    auto g_ = [](float t) {
        return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f;
    };
    float fx = g_(x / 0.95047f), fy = g_(y), fz = g_(z / 1.08883f);
    *L = 116.0f * fy - 16.0f;
    *A = 500.0f * (fx - fy);
    *B = 200.0f * (fy - fz);
}

inline void lab2rgb(float L, float A, float B, float* r, float* g, float* b) {
    float fy = (L + 16.0f) / 116.0f;
    float fx = fy + A / 500.0f;
    float fz = fy - B / 200.0f;
    auto g_ = [](float t) {
        float t3 = t * t * t;
        return t3 > 0.008856f ? t3 : (t - 16.0f / 116.0f) / 7.787f;
    };
    float x = g_(fx) * 0.95047f, y = g_(fy), z = g_(fz) * 1.08883f;
    auto f_ = [](float c) {
        return c > 0.0031308f ? 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f : 12.92f * c;
    };
    float R = f_(x * 3.1339f + y * -1.6170f + z * -0.4906f);
    float G = f_(x * -0.9785f + y * 1.9160f + z * 0.0333f);
    float Bl = f_(x * 0.0721f + y * -0.2290f + z * 1.4057f);
    *r = clampf(R, 0.0f, 1.0f) * 255.0f;
    *g = clampf(G, 0.0f, 1.0f) * 255.0f;
    *b = clampf(Bl, 0.0f, 1.0f) * 255.0f;
}

} // namespace

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_faceswap_offline_jni_NativeComposite_composite(
        JNIEnv* env, jobject /*thiz*/,
        jbyteArray jRegion, jbyteArray jFake, jbyteArray jMask,
        jint w, jint h, jint faceH,
        jfloat colorAbAlpha, jfloat interiorLf, jfloat ringLf,
        jfloat textureGain, jfloat grainFactor, jfloat unsharpAmount) {

    const jsize n = w * h;
    if (n <= 0 || faceH <= 0) return JNI_FALSE;
    jbyte* region = env->GetByteArrayElements(jRegion, nullptr);
    jbyte* fake = env->GetByteArrayElements(jFake, nullptr);
    jbyte* mask = env->GetByteArrayElements(jMask, nullptr);
    if (!region || !fake || !mask) {
        if (region) env->ReleaseByteArrayElements(jRegion, region, JNI_ABORT);
        if (fake) env->ReleaseByteArrayElements(jFake, fake, JNI_ABORT);
        if (mask) env->ReleaseByteArrayElements(jMask, mask, JNI_ABORT);
        return JNI_FALSE;
    }

    const float fh = (float)faceH;
    std::vector<float> oR(n), oG(n), oB(n);
    std::vector<float> fR(n), fG(n), fB(n);
    std::vector<float> m(n);
    for (int i = 0; i < n; i++) {
        int p = i * 4;
        oR[i] = (float)(region[p] & 0xFF);
        oG[i] = (float)(region[p + 1] & 0xFF);
        oB[i] = (float)(region[p + 2] & 0xFF);
        fR[i] = (float)(fake[p] & 0xFF);
        fG[i] = (float)(fake[p + 1] & 0xFF);
        fB[i] = (float)(fake[p + 2] & 0xFF);
        m[i] = mask[i] ? 1.0f : 0.0f;
    }

    // 1. feathered alpha (sigma ~ faceH/24 via pyramid blur)
    float sigmaFeather = std::max(1.5f, fh / 24.0f / 3.0f);
    std::vector<float> alpha(n);
    blurLarge(m, alpha, w, h, sigmaFeather);
    for (int i = 0; i < n; i++) alpha[i] = clampf(alpha[i], 0.0f, 1.0f);

    // 2. unsharp on fake (only where visible)
    if (unsharpAmount > 0.01f) {
        std::vector<float> bR(n), bG(n), bB(n);
        gaussianBlur(fR, bR, w, h, 2.0f);
        gaussianBlur(fG, bG, w, h, 2.0f);
        gaussianBlur(fB, bB, w, h, 2.0f);
        for (int i = 0; i < n; i++) {
            if (alpha[i] <= 0.002f) continue;
            fR[i] = clampf(fR[i] + (fR[i] - bR[i]) * unsharpAmount, 0.0f, 255.0f);
            fG[i] = clampf(fG[i] + (fG[i] - bG[i]) * unsharpAmount, 0.0f, 255.0f);
            fB[i] = clampf(fB[i] + (fB[i] - bB[i]) * unsharpAmount, 0.0f, 255.0f);
        }
    }

    // 3. interior very-low-frequency harmonization (identity-safe)
    {
        float sigma1 = fh / 2.5f;
        std::vector<float> dR(n), dG(n), dB(n);
        std::vector<float> tR(n), tG(n), tB(n);
        for (int i = 0; i < n; i++) {
            tR[i] = oR[i] - fR[i];
            tG[i] = oG[i] - fG[i];
            tB[i] = oB[i] - fB[i];
        }
        blurLarge(tR, dR, w, h, sigma1);
        blurLarge(tG, dG, w, h, sigma1);
        blurLarge(tB, dB, w, h, sigma1);
        for (int i = 0; i < n; i++) {
            if (alpha[i] <= 0.002f) continue;
            float a = alpha[i] * interiorLf;
            fR[i] = clampf(fR[i] + dR[i] * a, 0.0f, 255.0f);
            fG[i] = clampf(fG[i] + dG[i] * a, 0.0f, 255.0f);
            fB[i] = clampf(fB[i] + dB[i] * a, 0.0f, 255.0f);
        }
    }

    // 4. boundary ring harmonization
    {
        int kr = std::max(3, ((int)(fh / 10.0f)) | 1);
        std::vector<unsigned char> maskU(n), innerU(n);
        for (int i = 0; i < n; i++) maskU[i] = mask[i] ? 255 : 0;
        erodeBin(maskU, innerU, w, h, kr);
        float sigma2 = fh / 8.0f;
        std::vector<float> dR(n), dG(n), dB(n);
        std::vector<float> tR(n), tG(n), tB(n);
        for (int i = 0; i < n; i++) {
            tR[i] = oR[i] - fR[i];
            tG[i] = oG[i] - fG[i];
            tB[i] = oB[i] - fB[i];
        }
        blurLarge(tR, dR, w, h, sigma2);
        blurLarge(tG, dG, w, h, sigma2);
        blurLarge(tB, dB, w, h, sigma2);
        for (int i = 0; i < n; i++) {
            float ring = alpha[i] * (1.0f - (innerU[i] ? 1.0f : 0.0f));
            if (ring <= 0.002f) continue;
            float a = ring * ringLf;
            fR[i] = clampf(fR[i] + dR[i] * a, 0.0f, 255.0f);
            fG[i] = clampf(fG[i] + dG[i] * a, 0.0f, 255.0f);
            fB[i] = clampf(fB[i] + dB[i] * a, 0.0f, 255.0f);
        }
    }

    // 5. LAB a/b mean shift (stats over hard-mask pixels; apply only where visible)
    {
        double saO = 0, sbO = 0, saF = 0, sbF = 0;
        long cnt = 0;
        for (int i = 0; i < n; i++) {
            if (m[i] > 0.5f) {
                float L1, A1, B1, L2, A2, B2;
                rgb2lab(oR[i], oG[i], oB[i], &L1, &A1, &B1);
                rgb2lab(fR[i], fG[i], fB[i], &L2, &A2, &B2);
                saO += A1; sbO += B1; saF += A2; sbF += B2;
                cnt++;
            }
        }
        if (cnt > 32) {
            float dA = (float)((saO - saF) / cnt) * colorAbAlpha;
            float dB_ = (float)((sbO - sbF) / cnt) * colorAbAlpha;
            for (int i = 0; i < n; i++) {
                if (alpha[i] <= 0.002f) continue;
                float L, A, B;
                rgb2lab(fR[i], fG[i], fB[i], &L, &A, &B);
                A = clampf(A + dA, -128.0f, 128.0f);
                B = clampf(B + dB_, -128.0f, 128.0f);
                float r, g, b;
                lab2rgb(L, A, B, &r, &g, &b);
                fR[i] = r; fG[i] = g; fB[i] = b;
            }
        }
    }

    // 6. micro-texture transfer (clipped highpass of original) + synthetic grain
    {
        std::vector<float> bR(n), bG(n), bB(n);
        gaussianBlur(oR, bR, w, h, 1.6f);
        gaussianBlur(oG, bG, w, h, 1.6f);
        gaussianBlur(oB, bB, w, h, 1.6f);
        double acc = 0.0;
        long cnt = 0;
        for (int i = 0; i < n; i++) {
            if (m[i] > 0.5f) {
                float d = oR[i] - bR[i];
                acc += (double)d * d;
                cnt++;
            }
        }
        float sigma = cnt > 32 ? (float)std::sqrt(acc / cnt) : 0.0f;
        if (sigma > 0.3f) {
            float lim = 2.0f * sigma;
            unsigned long long rng = 1234567891234567ULL;
            float gscale = sigma * grainFactor;
            for (int i = 0; i < n; i++) {
                float wgt = m[i];
                if (wgt <= 0.0f) continue;
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                float noise = ((float)((rng >> 40) & 0xFFFF) / 32768.0f - 1.0f) * gscale;
                fR[i] += (clampf(oR[i] - bR[i], -lim, lim) * textureGain + noise) * wgt;
                fG[i] += (clampf(oG[i] - bG[i], -lim, lim) * textureGain + noise) * wgt;
                fB[i] += (clampf(oB[i] - bB[i], -lim, lim) * textureGain + noise) * wgt;
            }
        }
    }

    // 7. alpha blend into region
    for (int i = 0; i < n; i++) {
        float a = alpha[i];
        int p = i * 4;
        float r = fR[i] * a + oR[i] * (1.0f - a);
        float g = fG[i] * a + oG[i] * (1.0f - a);
        float b = fB[i] * a + oB[i] * (1.0f - a);
        region[p] = (jbyte)(unsigned char)clampi((int)(r + 0.5f), 0, 255);
        region[p + 1] = (jbyte)(unsigned char)clampi((int)(g + 0.5f), 0, 255);
        region[p + 2] = (jbyte)(unsigned char)clampi((int)(b + 0.5f), 0, 255);
        region[p + 3] = (jbyte)0xFF;
    }

    env->ReleaseByteArrayElements(jRegion, region, 0);
    env->ReleaseByteArrayElements(jFake, fake, JNI_ABORT);
    env->ReleaseByteArrayElements(jMask, mask, JNI_ABORT);
    return JNI_TRUE;
}
