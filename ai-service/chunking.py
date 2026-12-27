"""Các phương pháp chia đoạn (chunking) cho RAG (TASK-75).

Mọi chunker làm việc trên văn bản đã qua `normalize()` và trả về danh sách `Chunk` có vị trí ký tự.
Bất biến bắt buộc cho mọi đoạn `c` của văn bản `t`:

    normalize(t)[c.start_char:c.end_char] == c.text

Đánh giá truy hồi (TASK-76) dựa vào vị trí này để biết đoạn nào chứa bằng chứng, nên mọi chunker
chỉ được dời chỉ số, không được sửa chữ trong đoạn (không strip, không ghép tiêu đề vào text).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

# Khoảng trắng bất kỳ trừ xuống dòng (dấu cách, tab,  , ...).
_INLINE_WHITESPACE = re.compile(r"[^\S\n]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


@dataclass
class Chunk:
    text: str
    index: int
    start_char: int  # vị trí bắt đầu trong văn bản đã normalize
    end_char: int  # vị trí kết thúc, không tính (giống slice Python)
    method: str  # "fixed" | "recursive" | "semantic" | "structure" | "legal"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "method": self.method,
            "metadata": self.metadata,
        }


def normalize(text: str) -> str:
    """Chuẩn hóa văn bản nhưng GIỮ ranh giới dòng và đoạn văn.

    - Unicode NFC (tiếng Việt từ PDF/macOS hay ở dạng tổ hợp NFD, cùng chữ nhưng khác chuỗi).
    - `\\r\\n`, `\\r` -> `\\n`.
    - Trong một dòng: gộp khoảng trắng liên tiếp thành một dấu cách, bỏ khoảng trắng hai đầu dòng.
    - Từ 3 lần xuống dòng trở lên -> `\\n\\n` (ranh giới đoạn văn).
    - Bỏ khoảng trắng hai đầu cả văn bản.

    Hàm lũy đẳng: normalize(normalize(x)) == normalize(x).
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_INLINE_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Bỏ khoảng trắng hai đầu đoạn text[start:end] bằng cách dời chỉ số (không tạo chuỗi mới)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _rfind_whitespace(text: str, lo: int, hi: int) -> int:
    """Vị trí khoảng trắng cuối cùng trong text[lo:hi], -1 nếu không có.

    Văn bản đã normalize chỉ còn hai loại khoảng trắng là " " và "\\n".
    """
    return max(text.rfind(" ", lo, hi), text.rfind("\n", lo, hi))


def _find_whitespace(text: str, lo: int, hi: int) -> int:
    """Vị trí khoảng trắng đầu tiên trong text[lo:hi], -1 nếu không có."""
    hits = [i for i in (text.find(" ", lo, hi), text.find("\n", lo, hi)) if i != -1]
    return min(hits) if hits else -1


def _validate_size_overlap(size: int, overlap: int) -> None:
    if size <= 0 or overlap < 0 or overlap >= size // 2:
        raise ValueError("Require size > 0 and 0 <= overlap < size/2")


# ---------------------------------------------------------------------------------------------
# 1. Cắt cố định
# ---------------------------------------------------------------------------------------------


def chunk_fixed(text: str, size: int = 1000, overlap: int = 0) -> list[Chunk]:
    """Chia theo số ký tự cố định, cắt ở ranh giới từ, hai đoạn liền nhau gối lên nhau tối đa `overlap` ký tự.

    Cùng thuật toán với `ingest.chunk_text` cũ, khác ở chỗ: giữ xuống dòng, trả về vị trí ký tự.
    Từ dài hơn nửa đoạn (ví dụ URL) thì cắt cứng.
    """
    _validate_size_overlap(size, overlap)

    text = normalize(text)
    length = len(text)
    chunks: list[Chunk] = []
    start = 0
    while start < length:
        # Đầu đoạn không nằm trên khoảng trắng, để không phí chỗ trong `size`.
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break
        end = min(start + size, length)
        if end < length:
            # Lùi về khoảng trắng gần nhất (kể cả chính vị trí `end`), nhưng không lùi quá nửa đoạn.
            cut = _rfind_whitespace(text, start + size // 2, end + 1)
            if cut != -1:
                end = cut
        s, e = _trim(text, start, end)
        if s < e:
            chunks.append(Chunk(text[s:e], len(chunks), s, e, "fixed"))
        if end >= length:
            break
        # end >= start + size/2 và overlap < size/2 nên next_start > start: vòng lặp luôn tiến.
        next_start = end - overlap
        space = _find_whitespace(text, next_start, end)
        if space != -1:
            next_start = space + 1  # đoạn sau bắt đầu ở đầu một từ, không giữa từ
        start = next_start
    return chunks


# ---------------------------------------------------------------------------------------------
# 2. Cắt đệ quy
# ---------------------------------------------------------------------------------------------

# Thứ tự từ ranh giới "thô" đến "mịn": đoạn văn -> dòng -> câu -> từ.
RECURSIVE_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", " ")


def _recursive_spans(
    text: str, start: int, end: int, size: int, overlap: int, separators: tuple[str, ...]
) -> list[tuple[int, int]]:
    """Theo thuật toán LangChain `RecursiveCharacterTextSplitter._split_text` (gần giống), giữ vị trí ký tự.

    1. Chọn dấu tách THÔ NHẤT có mặt trong khoảng, tách thành các mảnh cùng cấp.
    2. Mảnh vừa `size` -> để dành; các mảnh để dành LIỀN NHAU được gộp lại (`_merge_spans`).
    3. Gặp mảnh quá dài -> gộp xong nhóm đang để dành, rồi đệ quy RIÊNG mảnh đó với dấu tách mịn hơn.
       Vì vậy một đoạn không bao giờ trộn phần đầu của mảnh quá dài với mảnh vừa đứng trước nó.
    4. Hết dấu tách (vd một từ dài hơn size) -> cắt cứng theo size.

    Khác LangChain (có chủ ý): dấu tách dính vào mảnh BÊN TRÁI (LangChain mặc định dính vào mảnh bên
    phải), để câu giữ dấu chấm của nó; độ dài tính trên chữ gốc giữa hai đầu đoạn, không cộng dấu tách.
    """
    s, e = _trim(text, start, end)
    if s >= e:
        return []
    if e - s <= size:
        return [(s, e)]

    for level, sep in enumerate(separators):
        bounds: list[int] = []
        pos = text.find(sep, s, e)
        while pos != -1:
            cut = pos + len(sep)
            if cut < e:
                bounds.append(cut)
            pos = text.find(sep, cut, e)
        if bounds:
            break  # dấu tách thô nhất có trong khoảng
    else:
        hard = [_trim(text, i, min(i + size, e)) for i in range(s, e, size)]
        return [(a, b) for a, b in hard if a < b]

    finer = separators[level + 1:]
    result: list[tuple[int, int]] = []
    fitting: list[tuple[int, int]] = []  # các mảnh vừa size, liền nhau, chờ gộp
    prev = s
    for b in bounds + [e]:
        ps, pe = _trim(text, prev, b)
        prev = b
        if ps >= pe:
            continue
        if pe - ps <= size:
            fitting.append((ps, pe))
            continue
        if fitting:
            result.extend(_merge_spans(fitting, size, overlap))
            fitting = []
        result.extend(_recursive_spans(text, ps, pe, size, overlap, finer))
    if fitting:
        result.extend(_merge_spans(fitting, size, overlap))
    return result


def chunk_recursive(
    text: str,
    size: int = 1000,
    overlap: int = 0,
    separators: tuple[str, ...] = RECURSIVE_SEPARATORS,
) -> list[Chunk]:
    """Level 2 (Kamradt), gần giống `RecursiveCharacterTextSplitter` của LangChain (`_recursive_spans`).

    Tách bằng dấu tách thô nhất (đoạn văn), gộp các mảnh liền nhau cùng cấp cho gần `size`; chỉ mảnh
    nào quá dài mới bị tách tiếp bằng dấu mịn hơn (dòng -> câu -> từ), và được cắt RIÊNG.
    Gối đầu theo NGUYÊN MẢNH (như LangChain): đoạn mới mang theo các mảnh cuối của đoạn trước, tổng
    không quá `overlap` ký tự — luôn là câu/từ trọn vẹn; mảnh cuối dài hơn `overlap` thì không gối
    (khác cắt cố định, luôn gối gần đủ `overlap`).
    """
    _validate_size_overlap(size, overlap)
    if not separators:
        raise ValueError("separators must not be empty")

    text = normalize(text)
    spans = _recursive_spans(text, 0, len(text), size, overlap, tuple(separators))
    return [Chunk(text[s:e], i, s, e, "recursive") for i, (s, e) in enumerate(spans)]


def _merge_spans(
    pieces: list[tuple[int, int]], size: int, overlap: int = 0
) -> list[tuple[int, int]]:
    """Gộp tham lam các mảnh liền nhau (mỗi mảnh <= size) thành khoảng <= size.

    Gối đầu theo nguyên mảnh: khoảng mới mang theo các mảnh cuối của khoảng trước, tổng <= overlap.
    """
    merged: list[tuple[int, int]] = []
    current: list[tuple[int, int]] = []
    for piece in pieces:
        if current and piece[1] - current[0][0] > size:
            merged.append((current[0][0], current[-1][1]))
            # Không bao giờ giữ cả khoảng trước (bỏ current[0]), và phải còn chỗ cho mảnh mới.
            keep: list[tuple[int, int]] = []
            for prev in reversed(current[1:]):
                if current[-1][1] - prev[0] > overlap or piece[1] - prev[0] > size:
                    break
                keep.insert(0, prev)
            current = keep
        current.append(piece)
    if current:
        merged.append((current[0][0], current[-1][1]))
    return merged


# ---------------------------------------------------------------------------------------------
# 3. Cắt ngữ nghĩa (Kamradt, "5 Levels of Text Splitting", cấp 4)
# ---------------------------------------------------------------------------------------------

# Nhận danh sách chuỗi, trả về vector theo đúng thứ tự. Truyền từ ngoài vào để: service dùng embedding
# thật qua LiteLLM, test dùng embedding giả (không mạng, không phí).
EmbedFn = Callable[[list[str]], Sequence[Sequence[float]]]

# Ranh giới câu: khoảng trắng sau . ? ! hoặc xuống dòng (văn bản đã normalize).
_SENTENCE_GAP = re.compile(r"(?<=[.?!])[ \n]+|\n+")


def _sentence_spans(text: str, max_size: int) -> list[tuple[int, int]]:
    """Tách văn bản đã normalize thành câu (vị trí ký tự), cùng biểu thức `(?<=[.?!])\\s+` với bản gốc
    của Kamradt và `SemanticChunker` (LangChain). Câu dài hơn max_size -> chia thành vài mảnh gần
    max_size theo ranh giới từ (không chia thành từng từ lẻ)."""
    spans: list[tuple[int, int]] = []
    prev = 0
    for gap in list(_SENTENCE_GAP.finditer(text)) + [None]:
        end = gap.start() if gap else len(text)
        s, e = _trim(text, prev, end)
        if s < e:
            spans.extend(_recursive_spans(text, s, e, max_size, 0, (" ",)))
        if gap:
            prev = gap.end()
    return spans


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - dot / (na * nb)


def _percentile(values: list[float], p: float) -> float:
    """Phân vị nội suy tuyến tính (giống numpy.percentile mặc định), để không phụ thuộc numpy."""
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def min_semantic_chunks(text: str, params: dict | None = None) -> int:
    """Cận DƯỚI số đoạn mà `chunk_semantic` sẽ tạo, tính KHÔNG cần embedding: mỗi đoạn dài tối đa `max_size`
    ký tự nên cần ít nhất tổng độ dài các câu / max_size đoạn. Dùng để từ chối file chắc chắn vượt giới hạn
    trước khi tốn phí. Tham số không hợp lệ -> 0 (để `chunk()` báo lỗi như thường)."""
    max_size = (params or {}).get("max_size", 1000)
    if isinstance(max_size, bool) or not isinstance(max_size, (int, float)) or not 0 < max_size <= MAX_CHUNK_CHARS:
        return 0
    max_size = int(max_size)
    spans = _sentence_spans(normalize(text), max_size)
    return math.ceil(sum(e - s for s, e in spans) / max_size)


def chunk_semantic(
    text: str,
    embed_fn: EmbedFn,
    *,
    breakpoint_percentile: float = 95,
    buffer: int = 1,
    min_size: int = 200,
    max_size: int = 1000,
) -> list[Chunk]:
    """Cắt ở chỗ nội dung đổi chủ đề, đo bằng khoảng cách embedding giữa các câu liền nhau.

    1. Tách câu. Mỗi câu ghép với `buffer` câu trước và sau thành một "cửa sổ" (giảm nhiễu do câu ngắn).
    2. Embedding mọi cửa sổ trong MỘT lần gọi `embed_fn` (D1: một lượt gọi có phí cho cả tài liệu).
    3. Khoảng cách cosine giữa hai cửa sổ liền nhau. Khoảng cách > phân vị `breakpoint_percentile`
       của mọi khoảng cách -> cắt ở đó (đổi chủ đề).
    4. Nhóm dài hơn `max_size` -> gộp lại theo câu cho vừa; nhóm ngắn hơn `min_size` -> gộp vào nhóm
       bên cạnh nếu tổng vẫn <= max_size.

    Không gối đầu. `metadata.sentences` = số câu trong đoạn.
    """
    if max_size <= 0 or min_size < 0 or min_size > max_size:
        raise ValueError("Require max_size > 0 and 0 <= min_size <= max_size")
    if not 0 <= breakpoint_percentile <= 100:
        raise ValueError("breakpoint_percentile must be in [0, 100]")
    if buffer < 0:
        raise ValueError("buffer must be >= 0")

    text = normalize(text)
    sentences = _sentence_spans(text, max_size)
    if not sentences:
        return []

    # Nhóm câu theo chủ đề: mỗi nhóm là danh sách chỉ số câu liền nhau.
    groups: list[list[int]] = [list(range(len(sentences)))]
    if len(sentences) >= 2:
        windows = []
        for i in range(len(sentences)):
            lo = max(0, i - buffer)
            hi = min(len(sentences) - 1, i + buffer)
            windows.append(text[sentences[lo][0]:sentences[hi][1]])
        vectors = list(embed_fn(windows))
        if len(vectors) != len(windows):
            raise ValueError(f"embed_fn returned {len(vectors)} vectors for {len(windows)} inputs")
        distances = [_cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)]
        threshold = _percentile(distances, breakpoint_percentile)
        groups = []
        current = [0]
        for i, d in enumerate(distances):
            if d > threshold:  # cắt giữa câu i và i+1
                groups.append(current)
                current = []
            current.append(i + 1)
        groups.append(current)

    # Nhóm quá dài -> gộp theo câu cho vừa max_size.
    spans: list[tuple[int, int, int]] = []  # (start, end, số câu)
    for group in groups:
        for s, e in _merge_spans([sentences[i] for i in group], max_size):
            count = sum(1 for i in group if s <= sentences[i][0] and sentences[i][1] <= e)
            spans.append((s, e, count))

    # Nhóm quá ngắn -> gộp vào nhóm trước (hoặc nhóm sau, nếu là nhóm đầu) khi tổng vẫn vừa.
    merged: list[tuple[int, int, int]] = []
    for s, e, n in spans:
        if merged:
            ps, pe, pn = merged[-1]
            too_short = (pe - ps) < min_size or (e - s) < min_size
            if too_short and e - ps <= max_size:
                merged[-1] = (ps, e, pn + n)
                continue
        merged.append((s, e, n))

    return [
        Chunk(text[s:e], i, s, e, "semantic", {"sentences": n})
        for i, (s, e, n) in enumerate(merged)
    ]


# ---------------------------------------------------------------------------------------------
# 4. Cắt theo cấu trúc tài liệu (Document Specific Splitting, Kamradt cấp 3)
# ---------------------------------------------------------------------------------------------

# Markdown: "# Tiêu đề" ... "###### Tiêu đề".
_MD_HEADING = re.compile(r"^(#{1,6}) +(\S.*)$")
# Văn bản pháp luật/quy chế VN: "Chương I", "CHƯƠNG 2: ...", "Điều 5. ...". Sau số phải là dấu câu hoặc hết
# dòng, để dòng bị ngắt giữa câu kiểu "...quy định tại\nĐiều 5 của Luật này" KHÔNG bị nhận là đầu mục.
_LEGAL_HEADING = re.compile(
    r"^(Phần|PHẦN|Chương|CHƯƠNG|Mục|MỤC|Điều|ĐIỀU) +(\d+[a-z]?|[IVXLCDM]+)(?:[.:\-–]|$)"
)
_LEGAL_LEVEL = {"phần": 1, "chương": 2, "mục": 3, "điều": 4}
# Mục đánh số của bài báo/báo cáo: "1 Introduction", "2.1 Data", "3.2.1. Kết quả".
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.? +(\S.*)$")
# Tên mục chuẩn đứng một mình trên một dòng.
_NAMED_HEADING = re.compile(
    r"^(?:abstract|introduction|related work|background|methods?|methodology|approach|"
    r"experiments?|experimental setup|results?|evaluation|discussion|conclusions?|limitations|"
    r"references|acknowledge?ments?|appendix|tóm tắt|giới thiệu|tổng quan|phương pháp|"
    r"thực nghiệm|kết quả|thảo luận|kết luận|tài liệu tham khảo):?$",
    re.IGNORECASE,
)


def _heading(line: str) -> tuple[int, str] | None:
    """(cấp, tiêu đề) nếu dòng là đầu mục, ngược lại None. Cấp nhỏ = mục lớn."""
    m = _MD_HEADING.match(line)
    if m:
        return len(m.group(1)), m.group(2)
    m = _LEGAL_HEADING.match(line)
    if m:
        return _LEGAL_LEVEL[m.group(1).lower()], line
    m = _NUMBERED_HEADING.match(line)
    if m:
        title = m.group(2)
        # Phân biệt với mục liệt kê "1. Hỏi rõ vị trí ứng tuyển.": tiêu đề ngắn, viết hoa đầu,
        # không kết thúc bằng dấu câu.
        if (len(line) <= 80 and title[0].isupper() and title[-1] not in ".:;,?!"
                and len(title.split()) <= 12):
            return m.group(1).count(".") + 1, line
        return None
    if _NAMED_HEADING.match(line):
        return 1, line.rstrip(":")
    return None


_LEGAL_BARE = re.compile(r"^(Phần|PHẦN|Chương|CHƯƠNG|Mục|MỤC) +(\d+[a-z]?|[IVXLCDM]+)[.:]?$")


def _legal_name_lines(lines: list[str], i: int, max_lines: int = 5) -> tuple[str, int] | None:
    """K4: văn bản luật VN thường ghi "Chương II" rồi xuống dòng ghi tên chương IN HOA ("QUYỀN CỦA NHÀ NƯỚC"),
    tên dài thì xuống dòng tiếp ("THU HỒI ĐẤT, TRƯNG DỤNG ĐẤT; PHÁT TRIỂN, QUẢN LÝ" / "VÀ KHAI THÁC QUỸ ĐẤT").
    Trả về (tên đã nối bằng dấu cách, số dòng tên) để ghép vào tiêu đề ("Chương II. QUYỀN CỦA NHÀ NƯỚC"),
    ngược lại None. Chỉ nhận tối đa max_lines dòng liền nhau, ngắn, toàn chữ in hoa và không phải đầu mục
    (để không nuốt "Điều 1." hay đoạn nội dung); dừng ở dòng trống."""
    if not _LEGAL_BARE.match(lines[i].strip()):
        return None
    parts: list[str] = []
    for line in lines[i + 1:i + 1 + max_lines]:
        name = line.strip()
        if not name or len(name) > 150 or _heading(name):
            break
        if not any(ch.isalpha() for ch in name) or name != name.upper():
            break
        parts.append(name)
    if not parts:
        return None
    return " ".join(parts), len(parts)


@dataclass
class _Section:
    start: int  # đầu dòng tiêu đề (hoặc 0 với phần mở đầu không có tiêu đề)
    body_start: int  # sau dòng tiêu đề
    end: int
    path: list[str]  # tiêu đề các cấp, từ mục lớn đến mục chứa nó


def _sections(text: str) -> list[_Section]:
    """Chia văn bản đã normalize thành các mục liền nhau, phủ kín văn bản."""
    sections = [_Section(0, 0, len(text), [])]  # phần mở đầu trước đầu mục đầu tiên
    stack: list[tuple[int, str]] = []
    in_code_fence = False
    lines = text.split("\n")
    starts = []
    pos = 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    skip = 0
    for i, line in enumerate(lines):
        line_start, line_end = starts[i], starts[i] + len(line)
        if skip:  # dòng tên chương đã gộp vào tiêu đề ở vòng trước
            skip -= 1
            continue
        if line.startswith("```"):
            in_code_fence = not in_code_fence  # "# comment" trong khối code không phải tiêu đề
            continue
        if in_code_fence:
            continue
        found = _heading(line)
        if not found:
            continue
        level, title = found
        body_start = line_end
        merged = _legal_name_lines(lines, i)
        if merged:
            name, skip = merged
            title = f"{line.strip()}. {name}"
            body_start = starts[i + skip] + len(lines[i + skip])
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        sections[-1].end = line_start
        sections.append(_Section(line_start, body_start, len(text), [t for _, t in stack]))
    return [s for s in sections if _span_length(text, s.start, s.end) > 0]


def _span_length(text: str, start: int, end: int) -> int:
    s, e = _trim(text, start, end)
    return e - s


def _main_section(sections: list[_Section], start: int, end: int) -> _Section:
    """Mục mà đoạn [start, end) chứa nhiều NỘI DUNG nhất (không tính dòng tiêu đề)."""
    best, best_overlap = sections[0], -math.inf
    for sec in sections:
        if sec.start >= end:
            break
        if sec.end <= start:
            continue
        overlap = min(end, sec.end) - max(start, sec.body_start)
        if overlap > best_overlap:
            best, best_overlap = sec, overlap
    return best


def chunk_structure(
    text: str, size: int = 1000, overlap: int = 0, min_size: int = 200
) -> list[Chunk]:
    """Cắt tại đầu mục của tài liệu: mỗi mục (Markdown #, Chương/Điều, mục bài báo) là một đơn vị.

    1. Tìm đầu mục, chia văn bản thành các mục liền nhau (phần trước đầu mục đầu tiên là một mục riêng).
    2. Mục ngắn hơn `min_size` gộp với mục sau nếu tổng vẫn <= size. Mục chỉ có tiêu đề (ví dụ
       "Chương I" ngay trước "Điều 1") luôn gộp vào mục sau, để tiêu đề không đứng trơ một mình.
    3. Nhóm dài hơn `size` -> cắt đệ quy BÊN TRONG nhóm (gối đầu `overlap`), không vượt ranh giới mục.
    4. Không có đầu mục nào -> cả văn bản là một mục, kết quả giống hệt `chunk_recursive`.

    Tiêu đề KHÔNG ghép vào `text` (giữ bất biến vị trí); lưu ở `metadata.heading` (tiêu đề mục chính
    của đoạn) và `metadata.heading_path` (các cấp tiêu đề, ví dụ ["Chương I", "Điều 3"]).
    Đoạn đầu của mục vẫn chứa dòng tiêu đề vì đó là chữ gốc của tài liệu.
    """
    _validate_size_overlap(size, overlap)
    if not 0 <= min_size <= size:
        raise ValueError("Require 0 <= min_size <= size")

    text = normalize(text)
    sections = _sections(text)
    if not sections:
        return []

    # Gộp mục ngắn: mỗi nhóm là [start, end, có_nội_dung].
    groups: list[list] = []
    for sec in sections:
        has_body = _span_length(text, sec.body_start, sec.end) > 0
        if groups:
            g = groups[-1]
            if _span_length(text, g[0], g[1]) < min_size and (
                _span_length(text, g[0], sec.end) <= size or not g[2]
            ):
                g[1] = sec.end
                g[2] = g[2] or has_body
                continue
        groups.append([sec.start, sec.end, has_body])
    # Nhóm cuối quá ngắn -> gộp ngược vào nhóm trước nếu vừa.
    if (len(groups) >= 2 and _span_length(text, groups[-1][0], groups[-1][1]) < min_size
            and _span_length(text, groups[-2][0], groups[-1][1]) <= size):
        # pop() TRƯỚC rồi mới trỏ nhóm đứng trước. Bản cũ `groups[-2][1] = groups.pop()[1]` sai: Python tính vế phải
        # (pop) trước, nên groups[-2] trỏ lùi thêm một nhóm -> lặp một mục trong 2 đoạn (>= 3 nhóm) hoặc IndexError
        # (đúng 2 nhóm). Phát hiện 07/12 khi làm K4; ảnh hưởng TASK-76b ghi ở docs/tasks/2026-12-07/log-khoa.md.
        last = groups.pop()
        groups[-1][1] = last[1]

    chunks: list[Chunk] = []
    for g_start, g_end, _ in groups:
        for s, e in _recursive_spans(text, g_start, g_end, size, overlap, RECURSIVE_SEPARATORS):
            sec = _main_section(sections, s, e)
            chunks.append(Chunk(
                text[s:e], len(chunks), s, e, "structure",
                {"heading": sec.path[-1] if sec.path else None, "heading_path": list(sec.path)},
            ))
    return chunks


# ---------------------------------------------------------------------------------------------
# 5. Cắt theo điều, khoản, điểm (văn bản pháp luật Việt Nam)
# ---------------------------------------------------------------------------------------------

# Đầu khoản "1. ..." và đầu điểm "a) ..." ở đầu dòng. Chữ cái điểm theo bảng chữ Việt (không f, j, w, z; có đ).
_CLAUSE = re.compile(r"(\d{1,3})\. ")
_POINT = re.compile(r"([a-zđ])\) ")
_POINT_ORDER = "abcdđeghiklmnopqrstuvxy"
# Nhãn khoản trong heading_path: câu dẫn của khoản cắt ở độ dài này (đủ mang chủ thể/điều kiện, không quá dài).
_CLAUSE_LEAD_CHARS = 200


@dataclass
class _Unit:
    start: int
    end: int
    article: int  # chỉ số mục (_Section) chứa đơn vị
    clause: int | None = None  # số khoản; None = phần đầu điều hoặc mục không phải điều
    point: str | None = None  # chữ điểm nếu khoản bị tách theo điểm
    lead: tuple[int, int] | None = None  # câu dẫn của khoản (từ đầu khoản tới điểm đầu tiên)


def _is_article(sec: _Section) -> bool:
    return bool(sec.path) and sec.path[-1].lower().startswith("điều ")


def _line_starts(text: str, start: int, end: int) -> list[int]:
    out, pos = [], start
    while pos < end:
        out.append(pos)
        nl = text.find("\n", pos, end)
        if nl == -1:
            break
        pos = nl + 1
    return out


def _numbered_lines(text: str, starts: list[int], pattern: re.Pattern, order) -> list[tuple[int, str]]:
    """Dòng bắt đầu bằng số khoản / chữ điểm, CHỈ nhận khi đúng thứ tự (1, 2, 3 / a, b, c...). Nhờ vậy năm
    ("2026. ...") hay khoản trích dẫn trong ngoặc của luật sửa đổi bắt đầu lại từ 1 không bị nhận nhầm."""
    out: list[tuple[int, str]] = []
    for pos in starts:
        m = pattern.match(text, pos)
        if not m:
            continue
        label = m.group(1)
        if order(out[-1][1] if out else None, label):
            out.append((pos, label))
    return out


def _next_clause(prev: str | None, label: str) -> bool:
    return int(label) == (int(prev) + 1 if prev else 1)


def _next_point(prev: str | None, label: str) -> bool:
    i = _POINT_ORDER.find(label)
    return i == (_POINT_ORDER.find(prev) + 1 if prev else 0)


def _legal_units(text: str, sections: list[_Section], size: int) -> list[_Unit]:
    """Đơn vị nhỏ nhất KHÔNG được cắt ngang (trừ khi tự nó dài hơn size):
    - mục không phải điều (phần mở đầu, chương chỉ có tiêu đề...): cả mục;
    - điều: phần đầu (tiêu đề + đoạn dẫn trước khoản 1), rồi từng khoản;
    - khoản dài hơn size: câu dẫn của khoản, rồi từng điểm."""
    units: list[_Unit] = []
    for idx, sec in enumerate(sections):
        if not _is_article(sec):
            units.append(_Unit(sec.start, sec.end, idx))
            continue
        clauses = _numbered_lines(text, _line_starts(text, sec.body_start, sec.end), _CLAUSE, _next_clause)
        bounds = [c[0] for c in clauses] + [sec.end]
        head_end = bounds[0]
        if _span_length(text, sec.start, head_end) > 0:
            units.append(_Unit(sec.start, head_end, idx))
        for (c_start, label), c_end in zip(clauses, bounds[1:]):
            number = int(label)
            points = _numbered_lines(text, _line_starts(text, c_start, c_end), _POINT, _next_point)
            lead = (c_start, points[0][0] if points else c_end)
            if _span_length(text, c_start, c_end) <= size or not points:
                units.append(_Unit(c_start, c_end, idx, number, None, lead))
                continue
            units.append(_Unit(c_start, lead[1], idx, number, None, lead))
            p_bounds = [p[0] for p in points] + [c_end]
            for (p_start, letter), p_end in zip(points, p_bounds[1:]):
                units.append(_Unit(p_start, p_end, idx, number, letter, lead))
    return [u for u in units if _span_length(text, u.start, u.end) > 0]


def _split_unit(text: str, u: _Unit, size: int, overlap: int) -> list[tuple[int, int]]:
    """Đơn vị dài hơn size: cắt đệ quy như `structure`, nhưng giữ số khoản / chữ điểm ("8. ", "a) ") dính với câu
    đầu. Không làm vậy thì dấu tách ". " khớp ngay "8. " và tách ra một đoạn chỉ có "8." (lỗi thấy ở K4, 27/12)."""
    s, e = _trim(text, u.start, u.end)
    m = _CLAUSE.match(text, s) or _POINT.match(text, s)
    marker = m.end() - s if m else 0
    if not marker:
        return _recursive_spans(text, s, e, size, overlap, RECURSIVE_SEPARATORS)
    spans = _recursive_spans(text, s + marker, e, size - marker, overlap, RECURSIVE_SEPARATORS)
    if spans:
        spans[0] = (s, spans[0][1])
    return spans


def _absorb_fragments(text: str, spans: list[tuple[int, int]], unit_of: list[int], size: int,
                      min_size: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Mảnh ngắn hơn min_size (đuôi câu sau khi cắt đệ quy) gộp vào mảnh liền trước, nếu không thì liền sau, khi
    cùng một đơn vị và tổng vẫn <= size."""
    out, owner = list(spans), list(unit_of)
    i = 0
    while i < len(out):
        s, e = out[i]
        if _span_length(text, s, e) < min_size and len(out) > 1:
            if i > 0 and owner[i - 1] == owner[i] and e - out[i - 1][0] <= size:
                out[i - 1] = (out[i - 1][0], e)
                del out[i], owner[i]
                continue
            if i + 1 < len(out) and owner[i + 1] == owner[i] and out[i + 1][1] - s <= size:
                out[i + 1] = (s, out[i + 1][1])
                del out[i], owner[i]
                continue
        i += 1
    return out, owner


def _clause_label(text: str, units: list[_Unit], start: int) -> str | None:
    """Nhãn cấp khoản cho heading_path của đoạn gồm các `units` (cùng một điều).
    "Khoản 3" / "Khoản 3-5"; đoạn chỉ chứa điểm của một khoản: "Khoản 3, điểm b-d: <câu dẫn của khoản>", để đoạn
    mang theo chủ thể/điều kiện mà các điểm không nhắc lại (dùng khi hiển thị và khi bật tiền tố tiêu đề)."""
    numbers = [u.clause for u in units if u.clause is not None]
    if not numbers:
        return None
    first, last = numbers[0], numbers[-1]
    head = next(u for u in units if u.clause is not None)
    if first != last:
        if not head.point:
            return f"Khoản {first}-{last}"
        # Đuôi điểm của khoản trước (quá ngắn để đứng riêng) gộp với khoản sau: vẫn mang câu dẫn của khoản trước.
        label = f"Khoản {first}, điểm {head.point} - khoản {last}"
    else:
        label = f"Khoản {first}"
        points = [u.point for u in units if u.point]
        if points:
            label += f", điểm {points[0]}" if points[0] == points[-1] else f", điểm {points[0]}-{points[-1]}"
    lead = head.lead
    if lead and start > lead[0]:  # đoạn không chứa câu dẫn của khoản -> mang câu dẫn theo nhãn
        a, b = _trim(text, lead[0], lead[1])
        lead_text = text[a:b].replace("\n", " ")
        if len(lead_text) > _CLAUSE_LEAD_CHARS:
            lead_text = lead_text[:_CLAUSE_LEAD_CHARS].rstrip() + "…"
        label += f": {lead_text}"
    return label


def chunk_legal(text: str, size: int = 1000, overlap: int = 0, min_size: int = 200) -> list[Chunk]:
    """Như `structure` (Phần > Chương > Mục > Điều) nhưng cắt tiếp tới khoản và điểm bên trong điều.

    1. Chia mục bằng đúng bộ phát hiện tiêu đề của `structure`.
    2. Trong mỗi điều, đơn vị là phần đầu điều và từng khoản; khoản dài hơn `size` tách thành câu dẫn và từng điểm.
       Khoản / điểm nhận theo dòng "1. ", "a) " và phải đúng thứ tự.
    3. Gộp tham lam các đơn vị LIỀN NHAU của CÙNG một điều tới `size`; không bao giờ cắt ngang một đơn vị vừa `size`.
       Mục không phải điều ngắn hơn `min_size` (ví dụ "Chương I" ngay trước "Điều 1") gộp vào mục sau, như `structure`.
    4. Đơn vị tự nó dài hơn `size` mới cắt đệ quy, giữ số khoản / chữ điểm dính với câu đầu; mảnh đuôi ngắn hơn
       `min_size` gộp lại vào mảnh bên cạnh của cùng đơn vị.
    5. Văn bản không có điều nào -> giống hệt `structure`.

    Giữ bất biến vị trí (text không bị sửa). `metadata.heading_path` thêm cấp khoản khi đoạn nằm trong một khoản
    hoặc một dãy khoản, ví dụ [..., "Điều 54. ...", "Khoản 1, điểm b-c: Các trường hợp ... bao gồm:"].
    """
    _validate_size_overlap(size, overlap)
    if not 0 <= min_size <= size:
        raise ValueError("Require 0 <= min_size <= size")
    text = normalize(text)
    sections = _sections(text)
    if not sections:
        return []
    if not any(_is_article(s) for s in sections):
        return [Chunk(c.text, c.index, c.start_char, c.end_char, "legal", c.metadata)
                for c in chunk_structure(text, size, overlap, min_size)]

    units = _legal_units(text, sections, size)
    # Gom đơn vị thành nhóm: mỗi nhóm <= size, hoặc là một đơn vị dài hơn size đứng riêng.
    groups: list[list[int]] = []
    for i, u in enumerate(units):
        if groups:
            g = groups[-1]
            first = units[g[0]]
            fits = _span_length(text, first.start, u.end) <= size and _span_length(text, units[g[-1]].start,
                                                                                    units[g[-1]].end) <= size
            same_article = first.article == u.article and _is_article(sections[u.article])
            prev = units[g[-1]]
            group_len = _span_length(text, first.start, prev.end)
            short_head = not _is_article(sections[first.article]) and group_len < min_size
            # Điểm của một khoản đã bị tách không gộp với khoản khác (trừ khi nhóm còn quá ngắn), để đoạn không
            # bắt đầu bằng "d) ..." của khoản trước rồi trộn sang khoản sau mà mất câu dẫn.
            split_clause = (prev.point or u.point) and prev.clause != u.clause and group_len >= min_size
            if _span_length(text, u.start, u.end) <= size and (
                (fits and same_article and not split_clause)
                or (short_head and (fits or not _has_body(text, sections[first.article])))
            ):
                g.append(i)
                continue
        groups.append([i])

    spans: list[tuple[int, int]] = []
    owner: list[int] = []  # nhóm của từng span
    for gi, g in enumerate(groups):
        first, last = units[g[0]], units[g[-1]]
        if len(g) == 1 and _span_length(text, first.start, first.end) > size:
            pieces = _split_unit(text, first, size, overlap)
        elif _span_length(text, first.start, last.end) > size:
            # Chỉ xảy ra khi tiêu đề chương/mục không có nội dung bị gộp vào đơn vị sau (để không đứng trơ):
            # cắt đơn vị sau như thường rồi kéo đầu mảnh đầu tiên về tiêu đề nếu vẫn vừa size.
            pieces = _split_unit(text, last, size, overlap) if len(g) == 2 else []
            s, _ = _trim(text, first.start, last.end)
            if pieces and pieces[0][1] - s <= size:
                pieces[0] = (s, pieces[0][1])
            else:
                pieces = _recursive_spans(text, s, last.end, size, overlap, RECURSIVE_SEPARATORS)
        else:
            s, e = _trim(text, first.start, last.end)
            pieces = [(s, e)] if s < e else []
        spans.extend(pieces)
        owner.extend([gi] * len(pieces))
    spans, owner = _absorb_fragments(text, spans, owner, size, min_size)

    chunks: list[Chunk] = []
    for (s, e), gi in zip(spans, owner):
        members = [units[i] for i in groups[gi]]
        sec = _main_section(sections, s, e)
        path = list(sec.path)
        if _is_article(sec):
            label = _clause_label(text, [u for u in members if sections[u.article] is sec], s)
            if label:
                path.append(label)
        chunks.append(Chunk(text[s:e], len(chunks), s, e, "legal",
                            {"heading": sec.path[-1] if sec.path else None, "heading_path": path}))
    return chunks


def _has_body(text: str, sec: _Section) -> bool:
    return _span_length(text, sec.body_start, sec.end) > 0


# ---------------------------------------------------------------------------------------------
# Điểm vào chung (hợp đồng: chunk(document, method, params) -> [Chunk])
# ---------------------------------------------------------------------------------------------

# Tham số hợp lệ của từng phương pháp. Giá trị mặc định nằm ở chữ ký từng hàm chunk_*.
METHOD_PARAMS: dict[str, frozenset[str]] = {
    "fixed": frozenset({"size", "overlap"}),
    "recursive": frozenset({"size", "overlap"}),
    "semantic": frozenset({"breakpoint_percentile", "buffer", "min_size", "max_size"}),
    "structure": frozenset({"size", "overlap", "min_size"}),
    "legal": frozenset({"size", "overlap", "min_size"}),
}
DEFAULT_METHOD = "fixed"
# Trần độ dài đoạn: text-embedding-3-small nhận tối đa 8.191 token mỗi đầu vào. Đo bằng tiktoken cl100k_base (04/12)
# trên dữ liệu TASK-76: tiếng Việt (MLQA-vi) trung bình 0,46 token/ký tự, tiếng Anh 0,21-0,24; đoạn 8.000 ký tự nhiều
# token nhất là 0,56 token/ký tự (~4.500 token), nên 8.000 ký tự vẫn dưới giới hạn.
MAX_CHUNK_CHARS = 8000
# Mặc định của chữ ký các hàm chunk_*.
# 0 từ 04/12/2026: TASK-76 (4 bộ đề, chạy thật 02/12) cho thấy gối đầu 150 ký tự không giúp truy hồi
# trên bộ nào mà tốn thêm 10-17% số đoạn; mặc định Conduit = fixed 1.000 ký tự, overlap 0.
DEFAULT_OVERLAP = 0
DEFAULT_MIN_SIZE = 200


# K4 (07/12/2026): "auto" KHÔNG phải một chunker mà là luật chọn chunker theo văn bản (detect_structure), nên không
# nằm trong METHOD_PARAMS. Chỉ nhận tham số mà CẢ HAI đích (structure, fixed) đều hiểu, để creator đặt một lần.
AUTO_METHOD = "auto"
AUTO_PARAMS = frozenset({"size", "overlap"})
# Luật trong docs/tasks/2026-12-07/tasks.md (K4): >= 3 tiêu đề VÀ phần văn bản thuộc mục có tiêu đề > 50%.
AUTO_MIN_HEADINGS = 3
AUTO_MIN_COVERAGE = 0.5


def detect_structure(text: str) -> str:
    """Chọn `structure` nếu văn bản có cấu trúc tiêu đề rõ, ngược lại chọn mặc định (`DEFAULT_METHOD`).

    Dùng lại đúng bộ phát hiện tiêu đề của `chunk_structure` (`_sections`), nên "có cấu trúc" ở đây cũng là
    cấu trúc mà chunk_structure sẽ cắt theo. Độ phủ = số ký tự thuộc các mục có tiêu đề (kể cả dòng tiêu đề)
    / tổng số ký tự sau normalize. Hai điều kiện cùng lúc để tránh hai kiểu nhận nhầm:
    - Ít tiêu đề (1-2 dòng trông giống tiêu đề trong văn bản trơn) -> structure gần như không khác recursive.
    - Nhiều tiêu đề nhưng chỉ ở cuối (ví dụ mục "References" sau một khối văn bản dài không chia mục)
      -> phần lớn văn bản vẫn không có cấu trúc.
    """
    text = normalize(text)
    if not text:
        return DEFAULT_METHOD
    headed = [s for s in _sections(text) if s.path]
    covered = sum(s.end - s.start for s in headed)
    if len(headed) >= AUTO_MIN_HEADINGS and covered / len(text) > AUTO_MIN_COVERAGE:
        return "structure"
    return DEFAULT_METHOD


def resolve_method(text: str, method: str, params: dict | None = None) -> str:
    """Đổi `auto` thành chunker thật cho văn bản này; phương pháp khác giữ nguyên (chunk() tự kiểm)."""
    if method != AUTO_METHOD:
        return method
    unknown = set(params or {}) - AUTO_PARAMS
    if unknown:
        raise ValueError(f"Unknown parameter(s) for 'auto': {sorted(unknown)}")
    return detect_structure(text)


def _scale_defaults(method: str, params: dict) -> None:
    """Người dùng chỉ đặt kích thước đoạn thì `overlap` / `min_size` MẶC ĐỊNH co theo cho hợp lệ.

    Không có bước này, `size` = 200 (không gửi overlap) bị từ chối vì overlap mặc định 150 >= 200/2,
    và `size` = 150 với structure/semantic bị từ chối vì min_size mặc định 200 > 150 — dù form cấu hình
    cho phép kích thước từ 100. Giá trị người dùng GỬI TƯỜNG MINH thì giữ nguyên và vẫn được kiểm chặt.
    """
    limit = params.get("max_size" if method == "semantic" else "size")
    if limit is None:
        return
    if "overlap" in METHOD_PARAMS[method] and "overlap" not in params:
        params["overlap"] = min(DEFAULT_OVERLAP, max(0, limit // 2 - 1))
    if "min_size" in METHOD_PARAMS[method] and "min_size" not in params:
        params["min_size"] = min(DEFAULT_MIN_SIZE, limit)


def chunk(
    text: str,
    method: str = DEFAULT_METHOD,
    params: dict | None = None,
    embed_fn: EmbedFn | None = None,
) -> list[Chunk]:
    """Gọi đúng chunker theo tên. Tham số lạ, sai kiểu hoặc vượt trần -> ValueError.

    `embed_fn` chỉ cần cho "semantic" (phương pháp duy nhất tốn phí embedding lúc cắt).
    `method` = "auto" -> chọn chunker bằng `detect_structure`; các đoạn trả về mang tên chunker thật (`Chunk.method`).
    """
    method = resolve_method(text, method, params)
    if method not in METHOD_PARAMS:
        raise ValueError(
            f"Unknown chunking method '{method}', expected one of {sorted([*METHOD_PARAMS, AUTO_METHOD])}"
        )
    params = dict(params or {})
    unknown = set(params) - METHOD_PARAMS[method]
    if unknown:
        raise ValueError(f"Unknown parameter(s) for '{method}': {sorted(unknown)}")
    for name, value in params.items():
        # bool là lớp con của int trong Python: chặn riêng để true/false không lọt thành 1/0.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Parameter '{name}' must be a number")
        if name != "breakpoint_percentile":
            if value != int(value):
                raise ValueError(f"Parameter '{name}' must be an integer")
            params[name] = int(value)
    for name in ("size", "max_size"):
        if params.get(name, 0) > MAX_CHUNK_CHARS:
            raise ValueError(f"Parameter '{name}' must be <= {MAX_CHUNK_CHARS}")
    _scale_defaults(method, params)

    if method == "fixed":
        return chunk_fixed(text, **params)
    if method == "recursive":
        return chunk_recursive(text, **params)
    if method == "structure":
        return chunk_structure(text, **params)
    if method == "legal":
        return chunk_legal(text, **params)
    if embed_fn is None:
        raise ValueError("Method 'semantic' requires an embedding function")
    return chunk_semantic(text, embed_fn, **params)
