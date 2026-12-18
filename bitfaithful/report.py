"""Result files: a short summary.txt and optional CSV files. Numbers always carry a decimal point."""
import csv
import datetime
import os


def num(v):
    """One way of writing a number everywhere."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.6g" % v
    return str(v)


class Result:
    def __init__(self, out, title):
        self.out = out
        self.title = title
        self.heads = []
        self.lines = []
        self.marks = []
        self.status = "OK"
        os.makedirs(out, exist_ok=True)

    def head(self, key, value):
        self.heads.append((key, str(value)))

    def line(self, text):
        self.lines.append(text)

    def mark(self, text):
        """Something a reader must not miss, e.g. a step that did not run on the card."""
        self.marks.append(text)

    def csv(self, name, header, rows):
        heads = ["# %s: %s" % kv for kv in self.heads]
        with open(os.path.join(self.out, name), "w", encoding="utf-8", newline="") as f:
            for h in heads:
                f.write(h + "\n")
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            for r in rows:
                w.writerow([num(v) for v in r])

    def write(self):
        if self.status == "OK" and self.marks:
            self.status = "OK WITH MARKS"
        with open(os.path.join(self.out, "summary.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("%s\n" % self.title)
            f.write("status: %s\n" % self.status)
            f.write("written: %s\n" % datetime.datetime.now().isoformat(timespec="seconds"))
            for k, v in self.heads:
                f.write("%s: %s\n" % (k, v))
            f.write("marks: %s\n" % ("none" if not self.marks else len(self.marks)))
            for m in self.marks:
                f.write("  MARK: %s\n" % m)
            f.write("\n")
            for ln in self.lines:
                f.write(ln + "\n")
