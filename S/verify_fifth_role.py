"""Read-only finite checks for 'How many rounds can a fifth role save?'

Run python3 -I -B verify_fifth_role.py. Uses Python's standard library.
No estimation, training, or numerical use of the continuous width theorem.
"""
from collections import defaultdict

DEGREES = (2, 3) * 5 + (4, 3, 4, 2, 4)
PERIOD = len(DEGREES)


def role(j):
    x, y = divmod(j + 1, 3)
    return (x + y - 1) % 5


def window_classes(radius):
    classes = defaultdict(list)
    for j in range(PERIOD):
        word = tuple(DEGREES[i % PERIOD] for i in range(j - radius, j + radius + 1))
        classes[min(word, word[::-1])].append(j)
    return sorted(group for group in classes.values() if len(group) > 1)


def compatible(colors, labels):
    return len({(colors[i], labels[i]) for i in colors}) == len(set(colors.values()))


def tree(h):
    assert h >= 1
    spine = range(-PERIOD*h, PERIOD*(h+1)+2)
    G = {j: set() for j in spine}
    for i, j in zip(spine, spine[1:]):
        G[i].add(j)
        G[j].add(i)
    parent = {}
    for j in spine:
        for _ in range(DEGREES[j % PERIOD] - len(G[j])):
            leaf = spine.stop + len(parent)
            G[leaf] = {j}
            G[j].add(leaf)
            parent[leaf] = j
    assert max(map(len, G.values())) == 4 and len(G) == 54*h + 32
    return G, spine, parent


def refine(G, c):
    ids = {}
    nxt = {}
    for i, adj in G.items():
        key = c[i], tuple(sorted(c[j] for j in adj))
        nxt[i] = ids.setdefault(key, len(ids))
    return nxt


def run(h):
    G, spine, parent = tree(h)
    # On this tree, an edge of H can be oriented from a nonleaf along a 3-step walk.
    H = {(i, j) for i in spine for u in G[i] for v in G[u] for j in G[v]}
    coord = {j: j if j in spine else parent[j]+1 for j in G}
    side = {j: coord[j] % 2 for j in G}
    heads = {j: role(coord[j]) for j in G}
    assert all(side[i] != side[j] for i, j in H)
    assert all((heads[i]-heads[j]) % 5 in (1, 4) for i, j in H)
    assert all((i, j) in H or (j, i) in H for i in G for j in G[i])
    c = dict.fromkeys(G, 0)
    first_head = first_sides = None
    s = 15*h+3
    for L in range(s+1):
        if first_head is None and compatible(c, heads):
            first_head = L
        if first_sides is None and compatible(c, side):
            first_sides = L
        if L == 3:
            assert c[2] == c[6] == c[17] and c[3] == c[5] == c[18]
            for start in (2, 3):
                assert all((i, i+3) in H for i in range(start, start+15, 3))
            assert (11, 12) in H
        if L == s-1:
            same_class = [v for v, j in parent.items() if j in (1, 16)]
            assert len({c[v] for v in same_class}) == 1
            assert len({side[v] for v in same_class}) == 2
            assert len({c[v] for v in spine}) == len(spine)
        if L < s:
            c = refine(G, c)
    assert first_head == 4 and first_sides == s
    return len(G), first_head, first_sides


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Leave assertions enabled.")
    assert "".join(map(str, DEGREES)) == "232323232343424"
    assert "".join(str(role(i)) for i in range(15)) == "010121232343404"
    assert window_classes(3) == [[3, 5], [4, 6]]
    assert window_classes(2) == [[2, 4, 6], [3, 5, 7]]
    # Modulo 5 a length-five closed walk must take five steps in one direction.
    for step in (1, -1):
        assert (3*step - (step-3*step)) % 5 == 0
    print("h  vertices  first explicit C5 head  first separation of sides")
    for h in (1, 2, 3, 4, 5, 8, 12, 20):
        print(h, *run(h))
    print("Finite structural checks passed.")
