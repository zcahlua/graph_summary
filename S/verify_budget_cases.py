"""有限结构与整数边界对照。运行 python3 -I -B verify_budget_cases.py。
不导入原核验程序，不训练。宽度换算以原稿覆盖定理为前提。
"""
from itertools import combinations, product


def pair(a, b):
    return (min(a, b), max(a, b))


def check_tree(h):
    # 在未平移的主干序号上生成度数。用截断度窗而非逐轮细化。
    period = tuple(map(int, "232323232343424"))
    labels = tuple(map(int, "010121232343404"))
    n = (2*h + 1)*15 + 2
    degrees = (period*(2*h+2))[:n]
    parents = [j for j, k in enumerate(degrees)
               for _ in range(k - 2 + int(j in (0, n-1)))]
    assert n + len(parents) == 54*h + 32
    # 树的冲突由距离 1、3 得到，删去双叶对。
    edges = {(i, i + step) for step in (1, 3) for i in range(n-step)}
    edges.update((j, n + i) for i, p in enumerate(parents)
                 for j in (p-2, p, p+2) if 0 <= j < n)
    degree = degrees + (1,)*len(parents)
    assert {pair(degree[i], degree[j]) for i, j in edges} == set(combinations(range(1, 5), 2))

    def window(i, r):
        left = degrees[max(0, i-r+1):i][::-1]
        right = degrees[i+1:i+r]
        return degrees[i], min(left, right), max(left, right)

    # 二轮三着色的显式证书，依据 08 版 trees.tex 的九状态表。
    rule = {(2, (3, 4)): 2, (3, (2,)): 0, (2, (3,)): 2,
            (3, (2, 4)): 1, (4, (3,)): 2, (3, (4,)): 1,
            (4, (2, 3)): 0, (2, (4,)): 1, (4, (2,)): 0}
    three = [rule[(degrees[i], tuple(sorted(set(degrees[max(0, i-1):i]+degrees[i+1:i+2]))))]
             for i in range(n)]
    three += [{2: 0, 3: 2, 4: 1}[degrees[p]] for p in parents]
    assert all(three[i] != three[j] for i, j in edges)

    # 两条五步闭走在三轮商图上的并。拿掉 11--12 作为正对照。
    ids = {}
    def color(j):
        return ids.setdefault(window(15*h+j, 3), len(ids))
    walks = [[color(j) for j in range(a, a+16, 3)] for a in (2, 3)]
    assert all(w[0] == w[-1] for w in walks)
    for a in (2, 3):
        assert all((j, j+3) in edges for j in range(15*h+a, 15*h+a+15, 3))
    assert (15*h+11, 15*h+12) in edges
    core = {pair(i, j) for w in walks for i, j in zip(w, w[1:])}
    extra = pair(color(11), color(12))
    assert len(ids) == 8 and len(core) == 9 and extra not in core
    # 利用五环旋转对称固定第一个像，枚举余下 5^7 种指派。
    def maps(edge_set):
        return sum(all((c[i]-c[j]) % 5 in (1, 4) for i, j in edge_set)
                   for tail in product(range(5), repeat=7) for c in [(0,)+tail])
    assert maps(core) == 2 and maps(core | {extra}) == 0

    views = [window(j, 4) for j in range(n)] + [window(p, 3) for p in parents]
    def valid_shift(shift):
        assignment = [labels[(j+shift) % 15] for j in list(range(n))+[p+1 for p in parents]]
        assert all((assignment[i]-assignment[j]) % 5 in (1, 4) for i, j in edges)
        return len(set(zip(views, assignment))) == len(set(views))
    assert valid_shift(0) and not valid_shift(-1)
    s = 15*h + 3
    assert window(15*h+1, s-2) == window(15*h+16, s-2)
    assert {15*h+1, 15*h+16}.issubset(parents)
    assert len({window(j, s-1) for j in range(n)}) == n
    print(h, n+len(parents), "K4, 3-coloring, C5 obstruction/control, shifted head, sides OK")


def check_thresholds():
    # 每项测试用给定尺度数，不能当成 d 的取值或连续域的独立证明。
    tested = 0
    for j in range(1, 101):
        for scale, factor in ((1, 1), (3, 2)):
            shared = scale*j
            early = shared - j*factor//4
            a, b, c = (shared - j*factor//3, shared - 2*j*factor//5, shared - j*factor//2)
            assert shared >= early >= a >= b >= c
            if j == 15:
                assert (shared, early, a, b, c) == ((15, 12, 10, 9, 8) if scale == 1 else (45, 38, 35, 33, 30))
            for budget in range(shared+1):
                def hit(mid):
                    return next((r for r, width in [(0, shared), (1, early), (2, a), (4, mid), (18, c)]
                                 if width <= budget), None)
                hits = hit(a), hit(b)
                if budget >= shared:
                    expected = (0, 0)
                elif budget >= early:
                    expected = (1, 1)
                elif budget >= a:
                    expected = (2, 2)
                elif budget >= b:
                    expected = (18, 4)
                elif budget >= c:
                    expected = (18, 18)
                else:
                    expected = (None, None)
                assert hits == expected
                tested += 1
    print(tested, "integer comparisons from width formulas OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    for size in (1, 2, 3, 4, 5, 8, 12, 20):
        check_tree(size)
    check_thresholds()
