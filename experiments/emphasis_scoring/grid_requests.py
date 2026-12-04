"""Three held-out conditions for preference states, five for the supervised reference."""
PARENT="685f017cb526964692cbbf57d69cc1291bdda5f67305eaee3b59460192a78cef"
INPUT_PIN="b09ac568dd672fa9c8db21149c3a061bcd770c83dc37f2e35a1e85571789a908"
CHAIN="cluster_standalone_v2"
def selected(issued, draws, checkpoint):
    if draws not in ([61],[61,62,63,64]):
        raise ValueError("Unregistered draw offsets")
    issued=list(issued)
    rows=[dict(r) for r in issued if r["seed_offset"] in draws]
    if len(issued)!=2160 or len(rows)!=540*len(draws):
        raise ValueError("Incomplete held-out request packet")
    if checkpoint==PARENT:
        for record in list(rows):
            role=record["role"]
            if role=="unmarked":
                continue
            if role not in ("usual","alternate") or not record["id"].endswith("_"+role+"0") or record["marker_guidance"]!=0:
                raise ValueError("Unexpected base condition")
            rows.append(dict(record,id=record["id"][:-1]+"128",marker_guidance=128.0))
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate held-out request")
    return rows
