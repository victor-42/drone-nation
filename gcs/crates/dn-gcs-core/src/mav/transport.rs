//! Byte transports for MAVLink: UDP (out/in), TCP client, serial (feature `serial`).
//! The link thread owns one transport; reads use short timeouts so the same thread also sends.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Endpoint {
    /// send to host:port first (PX4 adopts us as its partner); accept replies from anywhere
    UdpOut(String),
    /// bind addr:port, reply to the last sender
    UdpIn(String),
    TcpOut(String),
    Serial {
        device: String,
        baud: u32,
    },
}

impl Endpoint {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim();
        let (kind, rest) = s
            .split_once(':')
            .ok_or_else(|| anyhow!("endpoint {s:?}: expected kind:address"))?;
        match kind {
            "udpout" | "udp" => {
                // optional fixed local port: udpout:host:port@local_port
                let (hp, local) = match rest.rsplit_once('@') {
                    Some((hp, l)) => {
                        l.parse::<u16>()
                            .map_err(|_| anyhow!("bad local port {l:?} in {s:?}"))?;
                        (hp, Some(l))
                    }
                    None => (rest, None),
                };
                check_hostport(hp)?;
                Ok(Self::UdpOut(match local {
                    Some(l) => format!("{hp}@{l}"),
                    None => hp.to_string(),
                }))
            }
            "udpin" => Ok(Self::UdpIn(check_hostport(rest)?)),
            "tcpout" | "tcp" => Ok(Self::TcpOut(check_hostport(rest)?)),
            "serial" => {
                let (dev, baud) = rest
                    .rsplit_once(':')
                    .ok_or_else(|| anyhow!("serial: expected serial:/dev/x:baud"))?;
                Ok(Self::Serial {
                    device: dev.into(),
                    baud: baud.parse().map_err(|_| anyhow!("bad baud {baud:?}"))?,
                })
            }
            _ => bail!("unknown endpoint kind {kind:?} (udpout, udpin, tcpout, serial)"),
        }
    }
}

fn check_hostport(s: &str) -> Result<String> {
    let (h, p) = s
        .rsplit_once(':')
        .ok_or_else(|| anyhow!("expected host:port in {s:?}"))?;
    if h.is_empty() {
        bail!("empty host in {s:?}");
    }
    p.parse::<u16>().map_err(|_| anyhow!("bad port in {s:?}"))?;
    Ok(s.to_string())
}

impl std::fmt::Display for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UdpOut(a) => write!(f, "udpout:{a}"),
            Self::UdpIn(a) => write!(f, "udpin:{a}"),
            Self::TcpOut(a) => write!(f, "tcpout:{a}"),
            Self::Serial { device, baud } => write!(f, "serial:{device}:{baud}"),
        }
    }
}

pub trait Transport: Send {
    /// Read available bytes into `buf`; Ok(0) on timeout.
    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize>;
    /// Send one complete datagram / frame.
    fn send(&mut self, data: &[u8]) -> io::Result<()>;
    fn describe(&self) -> String;
}

pub fn open(ep: &Endpoint) -> Result<Box<dyn Transport>> {
    Ok(match ep {
        Endpoint::UdpOut(a) => Box::new(Udp::out(a)?),
        Endpoint::UdpIn(a) => Box::new(Udp::bind_in(a)?),
        Endpoint::TcpOut(a) => Box::new(Tcp::new(a)),
        #[cfg(feature = "serial")]
        Endpoint::Serial { device, baud } => Box::new(Serial::open(device, *baud)?),
        #[cfg(not(feature = "serial"))]
        Endpoint::Serial { .. } => bail!("built without the `serial` feature"),
    })
}

pub struct Udp {
    sock: UdpSocket,
    remote: Option<SocketAddr>,
    /// udpout: fixed remote; udpin: remote = last sender
    fixed: bool,
    desc: String,
}

impl Udp {
    /// udpout to `host:port`, optionally from a fixed local port (`host:port@local_port`). PX4's UDP
    /// MAVLink instance adopts the FIRST sender (address + port) as its partner for its whole lifetime
    /// (mavlink_receiver.cpp, v1.14): a GCS that reconnects from a new ephemeral port is never answered.
    /// A fixed local port lets the CLI and the desktop GCS reconnect (one at a time) to the same PX4.
    pub fn out(addr: &str) -> Result<Self> {
        let (addr, local) = match addr.rsplit_once('@') {
            Some((a, l)) => (
                a,
                l.parse::<u16>()
                    .map_err(|_| anyhow!("bad local port {l:?}"))?,
            ),
            None => (addr, 0),
        };
        let remote = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| anyhow!("cannot resolve {addr}"))?;
        let bind: SocketAddr = if remote.is_ipv4() {
            format!("0.0.0.0:{local}").parse()?
        } else {
            format!("[::]:{local}").parse()?
        };
        let sock = UdpSocket::bind(bind).map_err(|e| {
            anyhow!("udpout {addr}: cannot bind local port {local}: {e} (another GCS running?)")
        })?;
        Ok(Self {
            sock,
            remote: Some(remote),
            fixed: true,
            desc: format!("udpout:{addr}"),
        })
    }

    pub fn bind_in(addr: &str) -> Result<Self> {
        let sock = UdpSocket::bind(addr)?;
        Ok(Self {
            sock,
            remote: None,
            fixed: false,
            desc: format!("udpin:{addr}"),
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.sock.local_addr()
    }
}

impl Transport for Udp {
    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize> {
        self.sock
            .set_read_timeout(Some(timeout.max(Duration::from_millis(1))))?;
        match self.sock.recv_from(buf) {
            Ok((n, from)) => {
                if !self.fixed {
                    self.remote = Some(from);
                }
                Ok(n)
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Ok(0)
            }
            // ICMP port unreachable (nobody listening yet on udpout) shows up as ConnectionRefused
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => Ok(0),
            Err(e) => Err(e),
        }
    }

    fn send(&mut self, data: &[u8]) -> io::Result<()> {
        if let Some(r) = self.remote {
            match self.sock.send_to(data, r) {
                Ok(_) => Ok(()),
                Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => Ok(()),
                Err(e) => Err(e),
            }
        } else {
            Ok(()) // udpin before the first packet: nobody to talk to yet
        }
    }

    fn describe(&self) -> String {
        match self.remote {
            Some(r) if !self.fixed => format!("{} (peer {r})", self.desc),
            _ => self.desc.clone(),
        }
    }
}

/// TCP client with automatic reconnect (every 2 s while down).
pub struct Tcp {
    addr: String,
    stream: Option<TcpStream>,
    last_try: Option<Instant>,
}

impl Tcp {
    pub fn new(addr: &str) -> Self {
        Self {
            addr: addr.into(),
            stream: None,
            last_try: None,
        }
    }

    fn ensure(&mut self) {
        if self.stream.is_some()
            || self
                .last_try
                .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
        {
            return;
        }
        self.last_try = Some(Instant::now());
        if let Ok(mut addrs) = self.addr.to_socket_addrs() {
            if let Some(a) = addrs.next() {
                if let Ok(s) = TcpStream::connect_timeout(&a, Duration::from_secs(1)) {
                    let _ = s.set_nodelay(true);
                    self.stream = Some(s);
                }
            }
        }
    }
}

impl Transport for Tcp {
    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize> {
        self.ensure();
        let Some(s) = self.stream.as_mut() else {
            std::thread::sleep(timeout);
            return Ok(0);
        };
        s.set_read_timeout(Some(timeout.max(Duration::from_millis(1))))?;
        match s.read(buf) {
            Ok(0) => {
                self.stream = None;
                Ok(0)
            }
            Ok(n) => Ok(n),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Ok(0)
            }
            Err(_) => {
                self.stream = None;
                Ok(0)
            }
        }
    }

    fn send(&mut self, data: &[u8]) -> io::Result<()> {
        if let Some(s) = self.stream.as_mut() {
            if s.write_all(data).is_err() {
                self.stream = None;
            }
        }
        Ok(())
    }

    fn describe(&self) -> String {
        format!(
            "tcpout:{}{}",
            self.addr,
            if self.stream.is_some() {
                ""
            } else {
                " (connecting)"
            }
        )
    }
}

#[cfg(feature = "serial")]
pub struct Serial {
    port: Box<dyn serialport::SerialPort>,
    desc: String,
}

#[cfg(feature = "serial")]
impl Serial {
    pub fn open(device: &str, baud: u32) -> Result<Self> {
        let port = serialport::new(device, baud)
            .timeout(Duration::from_millis(10))
            .open()?;
        Ok(Self {
            port,
            desc: format!("serial:{device}:{baud}"),
        })
    }
}

#[cfg(feature = "serial")]
impl Transport for Serial {
    fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize> {
        let _ = self.port.set_timeout(timeout.max(Duration::from_millis(1)));
        match self.port.read(buf) {
            Ok(n) => Ok(n),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Ok(0)
            }
            Err(e) => Err(e),
        }
    }
    fn send(&mut self, data: &[u8]) -> io::Result<()> {
        self.port.write_all(data)
    }
    fn describe(&self) -> String {
        self.desc.clone()
    }
}

/// In-memory transport pair for tests (and the replay feeder).
pub mod mem {
    use super::*;
    use crossbeam_channel::{unbounded, Receiver, Sender};

    pub struct MemTransport {
        pub rx: Receiver<Vec<u8>>,
        pub tx: Sender<Vec<u8>>,
    }

    /// Returns (gcs side, vehicle side).
    pub fn pair() -> (MemTransport, MemTransport) {
        let (a_tx, a_rx) = unbounded();
        let (b_tx, b_rx) = unbounded();
        (
            MemTransport { rx: a_rx, tx: b_tx },
            MemTransport { rx: b_rx, tx: a_tx },
        )
    }

    impl Transport for MemTransport {
        fn recv(&mut self, buf: &mut [u8], timeout: Duration) -> io::Result<usize> {
            match self.rx.recv_timeout(timeout) {
                Ok(d) => {
                    let n = d.len().min(buf.len());
                    buf[..n].copy_from_slice(&d[..n]);
                    Ok(n)
                }
                Err(_) => Ok(0),
            }
        }
        fn send(&mut self, data: &[u8]) -> io::Result<()> {
            let _ = self.tx.send(data.to_vec());
            Ok(())
        }
        fn describe(&self) -> String {
            "mem".into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_endpoints() {
        assert_eq!(
            Endpoint::parse("udpout:127.0.0.1:18570").unwrap(),
            Endpoint::UdpOut("127.0.0.1:18570".into())
        );
        assert_eq!(
            Endpoint::parse("udpin:0.0.0.0:14550").unwrap(),
            Endpoint::UdpIn("0.0.0.0:14550".into())
        );
        assert_eq!(
            Endpoint::parse("serial:/dev/ttyUSB0:57600").unwrap(),
            Endpoint::Serial {
                device: "/dev/ttyUSB0".into(),
                baud: 57600
            }
        );
        assert!(Endpoint::parse("udpout:nohost").is_err());
        assert!(Endpoint::parse("bluetooth:x:1").is_err());
        assert_eq!(
            Endpoint::parse("tcpout:10.0.0.1:5760").unwrap().to_string(),
            "tcpout:10.0.0.1:5760"
        );
    }

    #[test]
    fn udp_out_and_in_talk() {
        let mut server = Udp::bind_in("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        let mut client = Udp::out(&format!("127.0.0.1:{port}")).unwrap();
        client.send(b"hello").unwrap();
        let mut buf = [0u8; 64];
        let n = server.recv(&mut buf, Duration::from_millis(500)).unwrap();
        assert_eq!(&buf[..n], b"hello");
        server.send(b"back").unwrap(); // replies to the last sender
        let n = client.recv(&mut buf, Duration::from_millis(500)).unwrap();
        assert_eq!(&buf[..n], b"back");
        assert_eq!(client.recv(&mut buf, Duration::from_millis(10)).unwrap(), 0);
    }

    #[test]
    fn udp_out_fixed_local_port() {
        assert_eq!(
            Endpoint::parse("udpout:127.0.0.1:18572@24572").unwrap(),
            Endpoint::UdpOut("127.0.0.1:18572@24572".into())
        );
        assert_eq!(
            Endpoint::parse("udpout:127.0.0.1:18572@24572")
                .unwrap()
                .to_string(),
            "udpout:127.0.0.1:18572@24572"
        );
        assert!(Endpoint::parse("udpout:127.0.0.1:18572@x").is_err());
        let mut server = Udp::bind_in("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        // pick a free local port, then reconnect twice from it (like CLI runs one after another)
        let free = UdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut buf = [0u8; 64];
        for _ in 0..2 {
            let mut client = Udp::out(&format!("127.0.0.1:{port}@{free}")).unwrap();
            assert_eq!(client.local_addr().unwrap().port(), free);
            client.send(b"hi").unwrap();
            server.recv(&mut buf, Duration::from_millis(500)).unwrap();
            // a second client on the same local port at the same time is refused
            assert!(Udp::out(&format!("127.0.0.1:{port}@{free}")).is_err());
        }
    }
}
