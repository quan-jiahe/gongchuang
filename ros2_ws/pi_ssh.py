"""Windows transfer helpers for the same verified Pi on different networks."""
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent/'装车准备_离线联调/18_树莓派台架上位机'
PIN = '192.168.77.2'
HOSTS = ('10.219.27.56', '192.168.1.7', '192.168.1.11', PIN, 'pi.local')
SSH=['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias='+PIN,
     '-o','UserKnownHostsFile=./pi_verified_host.txt','-o','GlobalKnownHostsFile=none',
     '-o','HostKeyAlgorithms=ssh-ed25519','-o','UpdateHostKeys=no']

def choose(host_override=None):
    # Check the pinned key before prompting. A listening port alone is insufficient.
    for host in ((host_override,) if host_override else HOSTS):
        print('检查 SSH',host,flush=True)
        try:
            probe=subprocess.run(SSH+['-v','-o','BatchMode=yes','-o','PreferredAuthentications=none',
                                 '-o','ConnectTimeout=3','pi@'+host,'true'],cwd=BENCH,
                                 stdin=subprocess.DEVNULL,capture_output=True,timeout=7)
        except subprocess.TimeoutExpired:
            continue
        if b'is known and matches the ED25519 host key' in probe.stderr:
            print('B3_SSH_OK',host,flush=True)
            return host
        if b'Host key verification failed' in probe.stderr:
            print('主机密钥不匹配，已跳过',host)
    raise SystemExit('未找到密钥匹配的树莓派，请核对网络、Pi 地址和 SSH 服务。')
