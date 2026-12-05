import io

from hf_trainer.protocol import (
    PROTOCOL_VERSION, ProtocolError, make_emitter, read_request, send_error,
    send_event, send_result,
)


def test_read_request_round_trip():
    stream = io.StringIO('{"id": 1, "method": "ping"}\n')
    assert read_request(stream) == {"id": 1, "method": "ping"}


def test_read_request_skips_blank_lines():
    stream = io.StringIO('\n\n{"id": 2, "method": "ping"}\n')
    assert read_request(stream)["id"] == 2


def test_read_request_eof_returns_none():
    assert read_request(io.StringIO("")) is None


def test_read_request_rejects_bad_json():
    stream = io.StringIO("not json\n")
    try:
        read_request(stream)
        assert False, "expected ProtocolError"
    except ProtocolError as exc:
        assert exc.code == "bad_json"


def test_read_request_rejects_missing_method():
    stream = io.StringIO('{"id": 3}\n')
    try:
        read_request(stream)
        assert False
    except ProtocolError as exc:
        assert exc.code == "bad_request"


def test_send_result_and_error_shapes():
    out = io.StringIO()
    send_result(out, 7, {"ok": True})
    send_error(out, 8, "internal", "boom")
    lines = out.getvalue().strip().split("\n")
    import json
    assert json.loads(lines[0]) == {"id": 7, "result": {"ok": True}}
    assert json.loads(lines[1]) == {"id": 8, "error": {"code": "internal", "message": "boom"}}


def test_emitter_binds_job_id():
    import json
    out = io.StringIO()
    emit = make_emitter(out, "job-1")
    emit("step", step=5, loss=1.5)
    payload = json.loads(out.getvalue())
    assert payload["event"] == "step"
    assert payload["job_id"] == "job-1"
    assert payload["loss"] == 1.5
