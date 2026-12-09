"""
Checks scripts/utils/amadeo_dir_encryption.py (CS-27): encrypting / decrypting a whole directory tree.

The point of most checks is safety: nothing outside the given directory may ever be changed, symlinks are never
followed, and a refused or cancelled run changes nothing at all. Everything runs on made-up files in a temporary
folder; the passphrase prompts and the confirmation prompt are replaced by canned answers.

Needs the 'cryptography' package (the media env has it). Exit code = number of failed checks.
"""
import builtins
import contextlib
import getpass
import hashlib
import io
import os
import pwd
import re
import shutil
import stat
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # up to tests/
from testlib import settings  # noqa: E402
settings.use_src()
sys.path.insert(0, os.path.join(settings.REPO_ROOT, "scripts", "utils"))

import amadeo_dir_encryption as direnc  # noqa: E402
from amadeo_utils.misc_utils import encrypted_names  # noqa: E402
from amadeo_utils.misc_utils.FileEncryption import AmadeoEncryption  # noqa: E402

# A file name that is not valid UTF-8 (Linux allows any bytes); labels containing it are printed escaped.
ODD_NAME = os.fsdecode(b"odd\xffname.txt")
MARKERS = (".trackerignore", ".nomedia", "sub/.metadata_never_index", "sub/deeper/.plexignore")
RANDOM_ENC = re.compile(r"^[0-9a-f]{32}\.enc$")

PASS_A = "correct horse battery staple"
PASS_B = "a different passphrase entirely"
failures = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    """Prints PASS/FAIL for one assertion and counts failures."""
    global failures
    if condition:
        print(f"PASS  {label}")
    else:
        failures += 1
        print(f"FAIL  {label}{' - ' + detail if detail else ''}")


def snapshot(top: str) -> dict:
    """
    Fingerprints a tree without following symlinks: {relative path: (kind, content hash / link target, mode)}.
    Two equal snapshots mean nothing in the tree was added, removed, changed or re-permissioned.
    """
    result = {}
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        for name in dirnames + filenames:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, top)
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                result[rel] = ("link", os.readlink(path), None)
            elif stat.S_ISREG(st.st_mode):
                with open(path, "rb") as f:
                    result[rel] = ("file", hashlib.sha256(f.read()).hexdigest(), stat.S_IMODE(st.st_mode))
            elif stat.S_ISDIR(st.st_mode):
                result[rel] = ("dir", None, None)
            else:
                result[rel] = ("other", None, stat.S_IMODE(st.st_mode))
    return result


def run_cli(args: list, passphrases: list, answer: str = "y") -> tuple:
    """
    Runs the script's main() in-process with canned input.

    Args:
        args: Command line arguments after the script name.
        passphrases: Answers given, in order, to each passphrase prompt.
        answer: The answer to every y/N prompt, or a list of answers given in order.

    Returns:
        tuple: (exit code, captured output, number of passphrase prompts actually shown).
    """
    queue = list(passphrases)
    asked = []

    def fake_getpass(prompt=""):
        asked.append(prompt)
        return queue.pop(0) if queue else ""

    old_argv, old_getpass, old_input = sys.argv, getpass.getpass, builtins.input
    sys.argv = ["amadeo_dir_encryption.py"] + args
    getpass.getpass = fake_getpass
    answers = list(answer) if isinstance(answer, list) else None
    builtins.input = lambda prompt="": (answers.pop(0) if answers else "") if answers is not None else answer
    out = io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(out):
            direnc.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    finally:
        sys.argv, getpass.getpass, builtins.input = old_argv, old_getpass, old_input
    return code, out.getvalue(), len(asked)


def real_dir_name(crypto, directory: str) -> str:
    """A folder's real name: from its encrypted name file if it has one, else its name on disk."""
    marker = os.path.join(directory, direnc.DIR_MARKER)
    if os.path.isfile(marker):
        return encrypted_names.unpack_named(crypto.load_and_decrypt(marker))[0]
    return os.path.basename(directory)


def real_rel(root: str, path: str, crypto) -> str:
    """The real relative path of a path below root: every folder in it translated through its name file."""
    parts = []
    current = os.path.dirname(path)
    while current != root:
        parts.append(real_dir_name(crypto, current))
        current = os.path.dirname(current)
    return os.path.join(*reversed(parts), os.path.basename(path)) if parts else os.path.basename(path)


def disk_path(root: str, rel: str, crypto) -> str:
    """Where a real relative path is on disk now: each folder in it found by its real name (hidden or not)."""
    current = root
    parts = rel.split("/")
    for part in parts[:-1]:
        for child in os.listdir(current):
            candidate = os.path.join(current, child)
            if os.path.isdir(candidate) and not os.path.islink(candidate) and real_dir_name(crypto, candidate) == part:
                current = candidate
                break
        else:
            return os.path.join(current, *parts[parts.index(part):])  # not found: a path that does not exist
    return os.path.join(current, parts[-1])


def hidden_name_map(root: str, passphrase: str, salt_path: str) -> dict:
    """
    Decrypts (in memory only) every .enc file under root and maps {original relative path: (enc path, contents)}
    for those whose name is stored inside. Used to find which random-named file holds which original.
    """
    crypto = AmadeoEncryption(passphrase, salt_path)
    found = {}
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for filename in filenames:
            path = os.path.join(dirpath, filename)
            if not filename.endswith(".enc") or os.path.islink(path):
                continue
            try:
                name, data = encrypted_names.unpack_named(crypto.load_and_decrypt(path))
            except Exception:
                continue
            if name is not None:
                found[real_rel(root, os.path.join(dirpath, name), crypto)] = (path, data)
    return found


def build_sandbox(base: str) -> tuple:
    """
    Makes a made-up tree: base/outside (must never change) and base/root (the directory to process), where root
    holds nested files, an empty file, a 0600 file, a pre-existing .enc, a FIFO, and symlinks pointing out of root.

    Returns:
        tuple: (root, outside, {relative path: original bytes} for every file that should be processed)
    """
    outside = os.path.join(base, "outside")
    root = os.path.join(base, "root")
    os.makedirs(os.path.join(outside, "nested"))
    with open(os.path.join(outside, "secret.txt"), "w") as f:
        f.write("outside the directory - must never be touched\n")
    with open(os.path.join(outside, "nested", "deep.txt"), "w") as f:
        f.write("also outside\n")

    originals = {
        "notes.txt": b"made-up shopping list: eggs, flour\n",
        "empty.dat": b"",
        "private.txt": b"permissions must survive\n",
        ".hidden": b"hidden files count too\n",
        "sub/data.bin": os.urandom(4096),
        "sub/deeper/report.md": b"# made-up report\n" * 200,
        "with space/a file.txt": b"spaces in names\n",
        "sub/" + ODD_NAME: b"a name that is not valid UTF-8\n",
    }
    for rel, data in originals.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    os.chmod(os.path.join(root, "private.txt"), 0o600)

    with open(os.path.join(root, "sub", "already.enc"), "wb") as f:
        f.write(b"not ours, and already named .enc")
    os.symlink(os.path.join(outside, "secret.txt"), os.path.join(root, "link_to_outside_file.txt"))
    os.symlink(outside, os.path.join(root, "link_to_outside_dir"))
    os.symlink("../notes.txt", os.path.join(root, "sub", "relative_link.txt"))
    os.makedirs(os.path.join(root, "x_empty"))  # an empty folder: its name is hidden and restored too
    os.mkfifo(os.path.join(root, "a_fifo"))
    # Indexer / media-scanner marker files, at the top and in a subdirectory: never encrypted.
    for rel in MARKERS:
        with open(os.path.join(root, rel), "wb") as f:
            f.write(b"")
    return root, outside, originals


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")  # labels may contain ODD_NAME
    base = tempfile.mkdtemp(prefix="check_dir_encryption_")
    try:
        # ---------------------------------------------------------------- refusals: nothing may change
        root, outside, originals = build_sandbox(os.path.join(base, "refusals"))
        parent = os.path.dirname(root)
        before = snapshot(parent)
        code, out, _ = run_cli(["encrypt", "refusals/root"], [PASS_A, PASS_A])
        check("relative path refused", code == 1 and "absolute" in out, out)
        # The filesystem root is checked on the guard function alone, never through main(): if the guard ever
        # broke, a main() run would walk (and could start encrypting) the real disk.
        for slash in ("/", "//", "/.", "/tmp/..", "///"):
            try:
                direnc.validate_root(slash)
                check(f"filesystem root refused: {slash!r}", False, "validate_root accepted it")
            except direnc.DirEncryptionError:
                check(f"filesystem root refused: {slash!r}", True)
        home = os.path.expanduser("~")
        dangerous = ["/home", home, home + "/", home + "/.", "/etc", "/etc/ssh", "/usr/local/bin", "/var/log", "/boot",
                     "/tmp", "/media", "/mnt", "/root", os.path.join(home, ".ssh"), os.path.join(home, ".config", "x"),
                     os.path.join(home, ".gnupg"), os.path.dirname(os.path.abspath(direnc.__file__)),
                     settings.REPO_ROOT, sys.prefix, os.path.dirname(sys.prefix)]
        dangerous += [e.pw_dir for e in pwd.getpwall() if e.pw_dir.startswith("/home/")]
        for path in dangerous:
            try:
                direnc.validate_root(path)
                check(f"dangerous directory refused: {path}", False, "validate_root accepted it")
            except direnc.DirEncryptionError:
                check(f"dangerous directory refused: {path}", True)
        # A mount point (a whole drive) - simulated, so no real mount is needed.
        real_ismount = direnc.os.path.ismount
        direnc.os.path.ismount = lambda p: os.path.realpath(p) == os.path.realpath(root)
        try:
            direnc.validate_root(root)
            check("mount point refused", False, "validate_root accepted it")
        except direnc.DirEncryptionError as e:
            check("mount point refused", "mount point" in str(e), str(e))
        finally:
            direnc.os.path.ismount = real_ismount
        # Folders inside a home directory and inside /tmp are allowed.
        inside_home = tempfile.mkdtemp(prefix="check_dir_encryption_", dir=home)
        try:
            check("a folder inside a home directory is allowed", direnc.validate_root(inside_home) == inside_home)
        finally:
            os.rmdir(inside_home)
        check("a folder inside /tmp is allowed", direnc.validate_root(root) == root)

        code, out, _ = run_cli(["encrypt", os.path.join(root, "link_to_outside_dir")], [PASS_A, PASS_A])
        check("symlinked directory refused", code == 1 and "symbolic link" in out, out)
        code, out, _ = run_cli(["encrypt", os.path.join(root, "nope")], [PASS_A, PASS_A])
        check("missing directory refused", code == 1, out)
        code, out, _ = run_cli(["encrypt", root, "--salt", os.path.join(base, "missing.salt")], [PASS_A, PASS_A])
        check("missing --salt file refused", code == 1 and "not found" in out, out)
        code, out, asked = run_cli(["encrypt", root], [PASS_A, PASS_A], answer="n")
        check("answering 'n' cancels before any passphrase prompt", code == 0 and asked == 0, out)
        code, out, _ = run_cli(["encrypt", root], [PASS_A, PASS_B])
        check("mismatched confirmation exits", code == 1 and "match" in out, out)
        code, out, _ = run_cli(["decrypt", root], [PASS_A])
        check("decrypt with no salt in the directory refused", code == 1 and "salt" in out, out)
        check("refused/cancelled runs changed nothing (and created no salt)", snapshot(parent) == before)

        # ---------------------------------------------------------------- encrypt / decrypt round trip
        root, outside, originals = build_sandbox(os.path.join(base, "roundtrip"))
        outside_before = snapshot(outside)
        code, out, asked = run_cli(["encrypt", root], [PASS_A, PASS_A])
        check("encrypt exits 0", code == 0, out)
        check("existing foreign .enc with no salt yet: warned before encrypting", "does not exist yet" in out, out)
        check("encrypt asks for the passphrase twice", asked == 2, str(asked))
        check("salt generated in the directory", os.path.isfile(os.path.join(root, "amadeo.salt")))
        hidden = hidden_name_map(root, PASS_A, os.path.join(root, "amadeo.salt"))
        for rel, data in originals.items():
            path = os.path.join(root, rel)
            enc_path, stored = hidden.get(rel, (None, None))
            check(f"encrypted under a random name in the same (hidden) folder: {rel}",
                  not os.path.exists(path) and enc_path is not None
                  and RANDOM_ENC.match(os.path.basename(enc_path)) is not None, str(enc_path))
            check(f"name and contents stored inside the encrypted data: {rel}", stored == data)
            if enc_path:
                with open(enc_path, "rb") as f:
                    enc = f.read()
                check(f"ciphertext differs from plaintext: {rel}", (not data or data not in enc) and len(enc) > 0)
        names_on_disk = " ".join(snapshot(root))
        check("no original file name visible anywhere on disk",
              not any(os.path.basename(rel) in names_on_disk for rel in originals), names_on_disk)
        check("no original folder name visible anywhere on disk",
              not any(name in names_on_disk for name in ("sub", "deeper", "with space")), names_on_disk)
        crypto_a = AmadeoEncryption(PASS_A, os.path.join(root, "amadeo.salt"))
        hidden_dirs = [r for r, v in snapshot(root).items() if v[0] == "dir"]
        check("every folder below the root renamed to random hex, with a name file",
              len(hidden_dirs) == 4 and all(
                  re.fullmatch(r"[0-9a-f]{32}", os.path.basename(r))
                  and os.path.isfile(os.path.join(root, r, direnc.DIR_MARKER)) for r in hidden_dirs), str(hidden_dirs))
        check("folder name files decrypt to the real names",
              sorted(real_dir_name(crypto_a, os.path.join(root, r)) for r in hidden_dirs)
              == ["deeper", "sub", "with space", "x_empty"], str(hidden_dirs))
        check("symlinked folder not renamed", os.path.islink(os.path.join(root, "link_to_outside_dir")))
        check("one .enc per original (plus the pre-existing one)",
              sum(r.endswith(".enc") for r in snapshot(root)) == len(originals) + 1)
        check("0600 permissions kept on the .enc",
              stat.S_IMODE(os.stat(hidden["private.txt"][0]).st_mode) == 0o600)
        with open(disk_path(root, "sub/already.enc", crypto_a), "rb") as f:
            check("existing .enc file left alone", f.read() == b"not ours, and already named .enc")
        check("no .enc.enc created", not os.path.exists(disk_path(root, "sub/already.enc.enc", crypto_a)))
        check("salt file not encrypted", not os.path.exists(os.path.join(root, "amadeo.salt.enc")))
        check("symlink to outside file still a symlink",
              os.path.islink(os.path.join(root, "link_to_outside_file.txt")))
        check("relative symlink inside a hidden folder still a symlink",
              os.path.islink(disk_path(root, "sub/relative_link.txt", crypto_a)))
        check("FIFO untouched", stat.S_ISFIFO(os.lstat(os.path.join(root, "a_fifo")).st_mode))
        for rel in MARKERS:
            check(f"marker file left alone by encrypt: {rel}", os.path.isfile(disk_path(root, rel, crypto_a)))
        check("marker files not reported as skipped (silent, like .salt)", ".trackerignore" not in out, out)
        check("symlinks and FIFO reported as skipped",
              "link_to_outside_dir" in out and "link_to_outside_file.txt" in out and "a_fifo" in out, out)
        check("OUTSIDE DIRECTORY UNCHANGED after encrypt", snapshot(outside) == outside_before)
        check("no temporary files left", not any(r.endswith(direnc.PARTIAL_SUFFIX) for r in snapshot(root)))

        # A file added later, encrypted without --salt: the directory's existing salt must be re-used (no second
        # salt), and the decrypt below must restore it along with the rest.
        salt_file = os.path.join(root, "amadeo.salt")
        with open(salt_file, "rb") as f:
            salt_bytes = f.read()
        originals["sub/added_later.txt"] = b"a made-up file added after the first encrypt\n"
        hidden_before = sorted(r for r, v in snapshot(root).items() if v[0] == "dir")
        with open(disk_path(root, "sub/added_later.txt", crypto_a), "wb") as f:
            f.write(originals["sub/added_later.txt"])
        # A new folder inside a hidden one: hidden on the next run; the already-hidden folders are left as they are.
        originals["sub/new_folder/inside.txt"] = b"in a folder made after the first encrypt\n"
        os.makedirs(disk_path(root, "sub/new_folder/x", crypto_a)[:-2])
        with open(disk_path(root, "sub/new_folder/inside.txt", crypto_a), "wb") as f:
            f.write(originals["sub/new_folder/inside.txt"])
        code, out, _ = run_cli(["encrypt", root], [PASS_A, PASS_A])
        check("re-encrypt without --salt: exits 0", code == 0, out)
        check("re-encrypt: same passphrase recognised as matching the existing files", "matches" in out, out)
        check("re-encrypt without --salt: existing salt re-used",
              "Salt file: " + salt_file in out and open(salt_file, "rb").read() == salt_bytes, out)
        check("re-encrypt without --salt: still exactly one salt file",
              [r for r in snapshot(root) if r.endswith(".salt")] == ["amadeo.salt"])
        check("re-encrypt without --salt: only the new files were processed",
              "Encrypted: 2 " in out and "sub/added_later.txt" in hidden_name_map(root, PASS_A, salt_file), out)
        check("re-encrypt: only the new folder was hidden; hidden folders kept their random names",
              "Folder names hidden: 1 " in out
              and set(hidden_before) <= {r for r, v in snapshot(root).items() if v[0] == "dir"}, out)

        # Decrypt: two wrong passphrases, then the right one.
        code, out, asked = run_cli(["decrypt", root], [PASS_B, PASS_B, PASS_A])
        check("decrypt: right passphrase on the 3rd attempt accepted", asked == 3 and "accepted" in out, out)
        for rel, data in originals.items():
            path = os.path.join(root, rel)
            ok = os.path.isfile(path) and not os.path.exists(path + ".enc")
            if ok:
                with open(path, "rb") as f:
                    ok = f.read() == data
            check(f"decrypted back to the original bytes: {rel}", ok)
        check("0600 permissions kept after decrypt",
              stat.S_IMODE(os.stat(os.path.join(root, "private.txt")).st_mode) == 0o600)
        check("foreign .enc reported as failed and left alone",
              code == 1 and os.path.isfile(os.path.join(root, "sub", "already.enc"))
              and "already.enc" in out.split("Failed")[-1], out)
        check("OUTSIDE DIRECTORY UNCHANGED after decrypt", snapshot(outside) == outside_before)
        check("salt file kept after decrypt", os.path.isfile(os.path.join(root, "amadeo.salt")))
        check("marker files still in place after decrypt",
              all(os.path.isfile(os.path.join(root, rel)) for rel in MARKERS))
        check("folder names restored, empty folder included, no name files left",
              os.path.isdir(os.path.join(root, "sub", "deeper")) and os.path.isdir(os.path.join(root, "with space"))
              and os.path.isdir(os.path.join(root, "x_empty"))
              and not any(r.endswith(direnc.DIR_MARKER) for r in snapshot(root)))

        # ---------------------------------------------------------------- 3 wrong passphrases: nothing changes
        root, outside, originals = build_sandbox(os.path.join(base, "wrongpass"))
        run_cli(["encrypt", root], [PASS_A, PASS_A])
        before = snapshot(root)
        code, out, asked = run_cli(["decrypt", root], [PASS_B, PASS_B, PASS_B, PASS_A])
        check("3 wrong passphrases: exits after exactly 3 prompts", code == 1 and asked == 3, out)
        check("3 wrong passphrases: nothing changed", snapshot(root) == before)

        # ---------------------------------------------------------------- a different passphrase on re-encrypt
        root, outside, originals = build_sandbox(os.path.join(base, "mixed"))
        os.remove(os.path.join(root, "sub", "already.enc"))  # only our own .enc files, so a match is clear-cut
        run_cli(["encrypt", root], [PASS_A, PASS_A])
        with open(os.path.join(root, "new.txt"), "wb") as f:
            f.write(b"added later\n")
        before = snapshot(root)
        code, out, _ = run_cli(["encrypt", root], [PASS_B, PASS_B], answer=["y", "n"])
        check("other passphrase: warned that it does not unlock the existing files", "does not unlock" in out, out)
        check("other passphrase, answered 'n': stops and changes nothing", code == 1 and snapshot(root) == before, out)
        code, out, _ = run_cli(["encrypt", root, "--yes"], [PASS_B, PASS_B])
        check("other passphrase with --yes: stops and changes nothing", code == 1 and snapshot(root) == before, out)
        code, out, _ = run_cli(["encrypt", root], [PASS_B, PASS_B], answer=["y", "y"])
        check("other passphrase, answered 'y': encrypts anyway",
              code == 0 and not os.path.exists(os.path.join(root, "new.txt")) and "Encrypted: 1 " in out, out)
        code, out, _ = run_cli(["encrypt", root], [PASS_A, PASS_A], answer=["y"])
        check("nothing new to encrypt: no passphrase asked", code == 0 and "Nothing to encrypt" in out, out)

        # ---------------------------------------------------------------- --salt is copied in and found later
        root, outside, originals = build_sandbox(os.path.join(base, "saltarg"))
        salt_src = os.path.join(base, "elsewhere", "mine.salt")
        os.makedirs(os.path.dirname(salt_src))
        with open(salt_src, "wb") as f:
            f.write(os.urandom(16))
        code, out, _ = run_cli(["encrypt", root, "--salt", salt_src], [PASS_A, PASS_A])
        copied = os.path.join(root, "mine.salt")
        check("--salt: encrypt exits 0", code == 0, out)
        check("--salt: salt copied into the directory", os.path.isfile(copied)
              and open(copied, "rb").read() == open(salt_src, "rb").read())
        check("--salt: no amadeo.salt generated", not os.path.exists(os.path.join(root, "amadeo.salt")))
        code, out, _ = run_cli(["decrypt", root], [PASS_A])
        check("--salt: decrypt finds the copied salt by itself", os.path.isfile(os.path.join(root, "notes.txt"))
              and "mine.salt" in out, out)

        # Salt files already inside the tree (top level and in a subdirectory) are never encrypted.
        root, outside, originals = build_sandbox(os.path.join(base, "saltintree"))
        in_root = os.path.join(root, "mine.salt")
        in_sub = os.path.join(root, "sub", "stray.salt")
        for path in (in_root, in_sub):
            with open(path, "wb") as f:
                f.write(os.urandom(16))
        salts_before = {"mine.salt": open(in_root, "rb").read(), "sub/stray.salt": open(in_sub, "rb").read()}
        code, out, _ = run_cli(["encrypt", root, "--salt", in_root], [PASS_A, PASS_A])
        check("salt in tree: encrypt exits 0", code == 0, out)
        crypto_s = AmadeoEncryption(PASS_A, in_root)
        check("salt in tree: .salt files untouched and not encrypted",
              all(os.path.isfile(disk_path(root, rel, crypto_s)) and open(disk_path(root, rel, crypto_s), "rb").read() == b
                  for rel, b in salts_before.items()))
        check("salt in tree: no copy made when --salt is already in the directory",
              sorted(n for n in os.listdir(root) if n.endswith(".salt")) == ["mine.salt"])

        # A different salt with the same name already in the directory: refuse.
        other = os.path.join(base, "elsewhere2", "mine.salt")
        os.makedirs(os.path.dirname(other))
        with open(other, "wb") as f:
            f.write(os.urandom(16))
        before = snapshot(root)
        code, out, _ = run_cli(["encrypt", root, "--salt", other], [PASS_A, PASS_A])
        check("different salt of the same name refused", code == 1 and "different salt" in out, out)
        check("that refusal changed nothing", snapshot(root) == before)

        # ---------------------------------------------------------------- keep going past failures
        root, outside, originals = build_sandbox(os.path.join(base, "partial"))
        # An output that already exists must not be overwritten: that one file fails, the rest go on.
        with open(os.path.join(root, "notes.txt.enc"), "wb") as f:
            f.write(b"pre-existing, must survive")
        with open(os.path.join(root, "leftover.txt" + direnc.PARTIAL_SUFFIX), "wb") as f:
            f.write(b"crash leftover")
        code, out, _ = run_cli(["encrypt", root, "--keep-names"], [PASS_A, PASS_A])
        check("collision: run reports failure (exit 1)", code == 1, out)
        check("collision: original kept", os.path.isfile(os.path.join(root, "notes.txt")))
        with open(os.path.join(root, "notes.txt.enc"), "rb") as f:
            check("collision: existing .enc not overwritten", f.read() == b"pre-existing, must survive")
        check("collision: other files still encrypted", os.path.isfile(os.path.join(root, "sub", "data.bin.enc")))
        check("leftover .amadeo-partial skipped and reported",
              os.path.isfile(os.path.join(root, "leftover.txt" + direnc.PARTIAL_SUFFIX))
              and "leftover temporary file" in out, out)

        # ---------------------------------------------------------------- --keep-names, and both kinds in one folder
        root, outside, originals = build_sandbox(os.path.join(base, "keepnames"))
        code, out, _ = run_cli(["encrypt", root, "--keep-names"], [PASS_A, PASS_A])
        check("--keep-names: every file is '<name>.enc'", code == 0 and all(
            os.path.isfile(os.path.join(root, rel) + ".enc") and not os.path.exists(os.path.join(root, rel))
            for rel in originals), out)
        salt_file = os.path.join(root, "amadeo.salt")
        crypto = AmadeoEncryption(PASS_A, salt_file)
        check("--keep-names: contents only (no name inside)",
              crypto.load_and_decrypt(os.path.join(root, "notes.txt.enc")) == originals["notes.txt"])
        # Add a hidden-name file, and one made by the single-file script's backend (AmadeoEncryption.encrypt_file).
        originals["mixed_hidden.txt"] = b"hidden-name file among old-style ones\n"
        with open(os.path.join(root, "mixed_hidden.txt"), "wb") as f:
            f.write(originals["mixed_hidden.txt"])
        run_cli(["encrypt", root], [PASS_A, PASS_A])
        originals["sub/from_old_script.txt"] = b"encrypted by amadeo_encryption.py\n"
        legacy_src = os.path.join(base, "from_old_script.txt")
        with open(legacy_src, "wb") as f:
            f.write(originals["sub/from_old_script.txt"])
        crypto.encrypt_file(legacy_src, disk_path(root, "sub/from_old_script.txt.enc", crypto))
        os.remove(disk_path(root, "sub/already.enc", crypto))  # not ours; would only add an expected failure
        code, out, _ = run_cli(["decrypt", root], [PASS_A])
        check("mixed folder: decrypt exits 0", code == 0, out)
        for rel, data in originals.items():
            path = os.path.join(root, rel)
            check(f"mixed folder: restored {rel}", os.path.isfile(path) and open(path, "rb").read() == data)
        check("mixed folder: no .enc left", not any(r.endswith(".enc") for r in snapshot(root)))
        try:
            parse_failed = False
            with contextlib.redirect_stdout(io.StringIO()):
                direnc.parse_args(["x", "decrypt", root, "--keep-names"])
        except SystemExit:
            parse_failed = True
        check("--keep-names is rejected for decrypt", parse_failed)

        # ---------------------------------------------------------------- a crafted .enc must not escape
        root, outside, originals = build_sandbox(os.path.join(base, "crafted"))
        run_cli(["encrypt", root, "--keep-names"], [PASS_A, PASS_A])
        crypto = AmadeoEncryption(PASS_A, os.path.join(root, "amadeo.salt"))
        bad_names = ["../escaped.txt", "../../outside/secret.txt", "..", ".", "a/b.txt",
                     os.path.join(base, "crafted_abs.txt"), "x\x00y"]  # absolute, but kept inside the test's folder
        for i, bad in enumerate(bad_names):
            # Built by hand, past pack_named's own check, as an attacker would.
            raw = os.fsencode(bad) if "\x00" not in bad else bad.encode()
            crypto.encrypt_and_save(encrypted_names.MAGIC + len(raw).to_bytes(2, "big") + raw + b"evil",
                                    os.path.join(root, "sub", f"crafted{i}.enc"))
        # Crafted folder name files too: a folder whose "real name" would move it out of its parent.
        bad_dir_names = ["../escaped_dir", "..", "a/b", os.path.join(base, "crafted_abs_dir")]
        for i, bad in enumerate(bad_dir_names):
            folder = os.path.join(root, f"crafted_dir{i}")
            os.makedirs(folder)
            raw = os.fsencode(bad)
            crypto.encrypt_and_save(encrypted_names.MAGIC + len(raw).to_bytes(2, "big") + raw,
                                    os.path.join(folder, direnc.DIR_MARKER))
        outside_before = snapshot(outside)
        parent_before = sorted(os.listdir(os.path.dirname(root)))
        code, out, _ = run_cli(["decrypt", root], [PASS_A])
        check("crafted folder names: refused, folders and their name files left in place",
              all(os.path.isfile(os.path.join(root, f"crafted_dir{i}", direnc.DIR_MARKER))
                  for i in range(len(bad_dir_names)))
              and not os.path.exists(os.path.join(base, "crafted_abs_dir")), out)
        check("crafted names: reported as failed",
              code == 1 and out.count("unsafe file name") >= len(bad_names) + len(bad_dir_names), out)
        check("crafted names: the crafted .enc files are left in place",
              all(os.path.isfile(os.path.join(root, "sub", f"crafted{i}.enc")) for i in range(len(bad_names))))
        check("crafted names: nothing written outside the directory",
              snapshot(outside) == outside_before and sorted(os.listdir(os.path.dirname(root))) == parent_before
              and not os.path.exists(os.path.join(base, "crafted_abs.txt")))
        check("crafted names: the genuine files still decrypted",
              open(os.path.join(root, "notes.txt"), "rb").read() == originals["notes.txt"])

        # ---------------------------------------------------------------- folder-name edge cases
        froot = os.path.join(base, "folders", "root")
        os.makedirs(os.path.join(froot, "only", "empty", "folders"))
        code, out, asked = run_cli(["encrypt", froot], [PASS_A, PASS_A])
        crypto_f = AmadeoEncryption(PASS_A, os.path.join(froot, "amadeo.salt"))
        check("folders only (no files): still hidden", code == 0 and "Folder names hidden: 3 " in out
              and not os.path.exists(os.path.join(froot, "only")), out)
        code, out, asked = run_cli(["decrypt", froot], [PASS_B, PASS_A])
        check("folders only: passphrase checked on a name file (wrong one rejected), names restored",
              code == 0 and asked == 2 and os.path.isdir(os.path.join(froot, "only", "empty", "folders"))
              and not any(r.endswith(direnc.DIR_MARKER) for r in snapshot(froot)), out)

        # An interrupted hide: the name file is written but the folder still has its real name.
        os.makedirs(os.path.join(froot, "halfway"))
        crypto_f.encrypt_and_save(encrypted_names.pack_named("halfway", b""),
                                  os.path.join(froot, "halfway", direnc.DIR_MARKER))
        code, out, _ = run_cli(["encrypt", froot], [PASS_A, PASS_A])
        check("interrupted hide: finished by the next encrypt",
              code == 0 and not os.path.exists(os.path.join(froot, "halfway"))
              and disk_path(froot, "halfway/x", crypto_f) != os.path.join(froot, "halfway", "x"), out)
        # The opposite half-state: restored name, name file not yet deleted. decrypt just removes the name file.
        code, out, _ = run_cli(["decrypt", froot], [PASS_A])
        os.makedirs(os.path.join(froot, "stale"))
        crypto_f.encrypt_and_save(encrypted_names.pack_named("stale", b""),
                                  os.path.join(froot, "stale", direnc.DIR_MARKER))
        code, out, _ = run_cli(["decrypt", froot], [PASS_A])
        check("interrupted restore: decrypt removes the leftover name file",
              code == 0 and os.path.isdir(os.path.join(froot, "stale"))
              and not os.path.exists(os.path.join(froot, "stale", direnc.DIR_MARKER)), out)

        # A name file for a DIFFERENT name than the folder has (e.g. renamed by hand mid-way): not hidden, reported.
        os.makedirs(os.path.join(froot, "renamed_by_hand"))
        crypto_f.encrypt_and_save(encrypted_names.pack_named("original_name", b""),
                                  os.path.join(froot, "renamed_by_hand", direnc.DIR_MARKER))
        code, out, _ = run_cli(["encrypt", froot], [PASS_A, PASS_A])
        check("name file for a different name: folder left as it is and reported",
              code == 1 and os.path.isdir(os.path.join(froot, "renamed_by_hand")) and "different name" in out, out)
        os.remove(os.path.join(froot, "renamed_by_hand", direnc.DIR_MARKER))
        os.rmdir(os.path.join(froot, "renamed_by_hand"))

        # Restoring onto a name that is taken: refused, the hidden folder stays hidden with its name file.
        run_cli(["encrypt", froot], [PASS_A, PASS_A])
        os.makedirs(os.path.join(froot, "only"))  # a new, plain folder with the hidden one's real name
        with open(os.path.join(froot, "only", "keep.txt"), "wb") as f:
            f.write(b"must survive")
        hidden_only = [os.path.join(froot, d) for d in os.listdir(froot)
                       if os.path.isfile(os.path.join(froot, d, direnc.DIR_MARKER))
                       and real_dir_name(crypto_f, os.path.join(froot, d)) == "only"]
        code, out, _ = run_cli(["decrypt", froot], [PASS_A])
        check("restore onto a taken name: reported, nothing overwritten, hidden folder kept",
              code == 1 and "already exists" in out and len(hidden_only) == 1 and os.path.isdir(hidden_only[0])
              and open(os.path.join(froot, "only", "keep.txt"), "rb").read() == b"must survive", out)

        # --keep-names leaves folder names alone.
        kroot = os.path.join(base, "folders_keep", "root")
        os.makedirs(os.path.join(kroot, "visible"))
        with open(os.path.join(kroot, "visible", "f.txt"), "wb") as f:
            f.write(b"x")
        code, out, _ = run_cli(["encrypt", kroot, "--keep-names"], [PASS_A, PASS_A])
        check("--keep-names: folder keeps its name and gets no name file",
              code == 0 and os.path.isfile(os.path.join(kroot, "visible", "f.txt.enc"))
              and not os.path.exists(os.path.join(kroot, "visible", direnc.DIR_MARKER)), out)

        # ---------------------------------------------------------------- the name packing on its own
        for name in ("notes.txt", ODD_NAME, "ünïcödé €.md", ".hidden", "x" * 255):
            data = os.urandom(100)
            check(f"pack/unpack round trip: {name[:20]!r}",
                  encrypted_names.unpack_named(encrypted_names.pack_named(name, data)) == (name, data))
        check("unpack: old-style data comes back unchanged with no name",
              encrypted_names.unpack_named(b"plain old contents") == (None, b"plain old contents"))
        for bad in ("", ".", "..", "a/b", "x\x00y"):
            try:
                encrypted_names.pack_named(bad, b"")
                check(f"pack refuses unsafe name {bad!r}", False)
            except encrypted_names.NamedPayloadError:
                check(f"pack refuses unsafe name {bad!r}", True)
        for damaged in (encrypted_names.MAGIC, encrypted_names.MAGIC + b"\x00", encrypted_names.MAGIC + b"\x00\x09abc"):
            try:
                encrypted_names.unpack_named(damaged)
                check(f"unpack refuses a damaged header ({len(damaged)} bytes)", False)
            except encrypted_names.NamedPayloadError:
                check(f"unpack refuses a damaged header ({len(damaged)} bytes)", True)

        # ---------------------------------------------------------------- an empty directory
        empty = os.path.join(base, "empty")
        os.makedirs(empty)
        code, out, asked = run_cli(["encrypt", empty], [PASS_A, PASS_A])
        check("empty directory: nothing to do, no prompt, no salt",
              code == 0 and asked == 0 and os.listdir(empty) == [], out)
    finally:
        shutil.rmtree(base, ignore_errors=True)

    print(f"\n{failures} failure(s)")
    return failures


if __name__ == "__main__":
    sys.exit(main())
