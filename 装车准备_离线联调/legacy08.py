from pathlib import Path
from hashlib import sha256
import re,itertools
def recover(raw):
    a=raw.decode('utf-8-sig').replace('\r\n','\n')
    # The PC-only Demo01 changes were logging, detector-only mode and optional UART diagnostics.
    a=a.replace('LOG_PERIOD = 0.200\n','')
    a=re.sub(r'        detect_only = .*?\n        log_at = 0\.0\n','',a)
    a=re.sub(r'                now = time\.monotonic\(\)\n                if detect_only .*?                with state.changed:',r'                with state.changed:',a,flags=re.S)
    a=re.sub(r'def report_line\(mode:.*?def run_uart\(','def run_uart(',a,flags=re.S)
    a=a.replace(', *, log_reports: bool = False','').replace('    log_at = 0.0\n','')
    a=re.sub(r'                if log_reports and now >= log_at:.*?            state.stop.wait\(0\.005\)','            state.stop.wait(0.005)',a,flags=re.S)
    a=re.sub(r'    tests\.add_argument\("--detect-only".*?\n    parser\.add_argument\("--log-reports".*?\n','',a)
    a=re.sub(r'        if args.detect_only:.*?        import serial','        import serial',a,flags=re.S)
    a=a.replace(', log_reports=args.log_reports','')
    a=a.replace('Mode, Report, Team, encode_report','Mode, Report, encode_report').replace('                report = fresh_report(request, result, now)\n                packet = encode_report(request.command.mode, report)','                packet = encode_report(request.command.mode, fresh_report(request, result, now))')
    data=(a.rstrip()+'\n').encode('utf8')
    if sha256(data).hexdigest()!='83390a283b5f99588691761ad7344ca48d4c8ddd9601065fff774c61305a4e5b':
        raise ValueError('reviewed pre-Demo01 source mismatch')
    compile(data,'original_before_demo01.py','exec')
    return data
