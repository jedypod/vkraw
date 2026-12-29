use std::io;
use std::os::raw::*;
use std::path::{Path, PathBuf};
use std::str::Utf8Error;
use std::sync::Arc;

use percent_encoding::percent_decode;
use x11rb::protocol::xproto::{self, ConnectionExt};

use super::atoms::AtomName::None as DndNone;
use super::atoms::*;
use super::{util, CookieResultExt, X11Error, XConnection};

#[derive(Debug, Clone, Copy)]
pub enum DndState {
    Accepted,
    Rejected,
}

#[derive(Debug)]
pub enum DndDataParseError {
    EmptyData,
    InvalidUtf8(#[allow(dead_code)] Utf8Error),
    HostnameSpecified(#[allow(dead_code)] String),
    UnexpectedProtocol(#[allow(dead_code)] String),
    UnresolvablePath(#[allow(dead_code)] io::Error),
}

impl From<Utf8Error> for DndDataParseError {
    fn from(e: Utf8Error) -> Self {
        DndDataParseError::InvalidUtf8(e)
    }
}

impl From<io::Error> for DndDataParseError {
    fn from(e: io::Error) -> Self {
        DndDataParseError::UnresolvablePath(e)
    }
}

pub struct Dnd {
    xconn: Arc<XConnection>,
    // Populated by XdndEnter event handler
    pub version: Option<c_long>,
    pub type_list: Option<Vec<xproto::Atom>>,
    // Populated by XdndPosition event handler
    pub source_window: Option<xproto::Window>,
    // Populated by SelectionNotify event handler (triggered by XdndPosition or XdndDrop)
    pub result: Option<Result<Vec<PathBuf>, DndDataParseError>>,
    // Set if XdndDrop arrived before SelectionNotify delivered the URI list
    pub drop_pending: Option<(xproto::Window, xproto::Window)>,
}

impl Dnd {
    pub fn new(xconn: Arc<XConnection>) -> Result<Self, X11Error> {
        Ok(Dnd {
            xconn,
            version: None,
            type_list: None,
            source_window: None,
            result: None,
            drop_pending: None,
        })
    }

    pub fn reset(&mut self) {
        self.version = None;
        self.type_list = None;
        self.source_window = None;
        self.result = None;
        self.drop_pending = None;
    }

    pub unsafe fn send_status(
        &self,
        this_window: xproto::Window,
        target_window: xproto::Window,
        state: DndState,
    ) -> Result<(), X11Error> {
        let atoms = self.xconn.atoms();
        let (accepted, action) = match state {
            DndState::Accepted => (1, atoms[XdndActionCopy]),
            DndState::Rejected => (0, atoms[DndNone]),
        };
        self.xconn
            .send_client_msg(target_window, target_window, atoms[XdndStatus] as _, None, [
                this_window,
                accepted,
                0,
                0,
                action as _,
            ])?
            .ignore_error();

        Ok(())
    }

    pub unsafe fn send_finished(
        &self,
        this_window: xproto::Window,
        target_window: xproto::Window,
        state: DndState,
    ) -> Result<(), X11Error> {
        let atoms = self.xconn.atoms();
        let (accepted, action) = match state {
            DndState::Accepted => (1, atoms[XdndActionCopy]),
            DndState::Rejected => (0, atoms[DndNone]),
        };
        self.xconn
            .send_client_msg(target_window, target_window, atoms[XdndFinished] as _, None, [
                this_window,
                accepted,
                action as _,
                0,
                0,
            ])?
            .ignore_error();

        Ok(())
    }

    pub unsafe fn get_type_list(
        &self,
        source_window: xproto::Window,
    ) -> Result<Vec<xproto::Atom>, util::GetPropertyError> {
        let atoms = self.xconn.atoms();
        self.xconn.get_property(
            source_window,
            atoms[XdndTypeList],
            xproto::Atom::from(xproto::AtomEnum::ATOM),
        )
    }

    pub unsafe fn convert_selection(&self, window: xproto::Window, time: xproto::Timestamp) {
        let atoms = self.xconn.atoms();
        self.xconn
            .xcb_connection()
            .convert_selection(
                window,
                atoms[XdndSelection],
                atoms[TextUriList],
                atoms[XdndSelection],
                time,
            )
            .expect_then_ignore_error("Failed to send XdndSelection event")
    }

    pub unsafe fn read_data(
        &self,
        window: xproto::Window,
    ) -> Result<Vec<c_uchar>, util::GetPropertyError> {
        let atoms = self.xconn.atoms();
        self.xconn.get_property(window, atoms[XdndSelection], atoms[TextUriList])
    }

    pub fn parse_data(&self, data: &mut [c_uchar]) -> Result<Vec<PathBuf>, DndDataParseError> {
        parse_uri_list(data)
    }
}

fn parse_uri_list(data: &[c_uchar]) -> Result<Vec<PathBuf>, DndDataParseError> {
    // Some X11/GTK2 drag sources append trailing NUL bytes to text/uri-list.
    let mut slice = data;
    while let Some(&0) = slice.last() {
        slice = &slice[..slice.len() - 1];
    }
    if slice.is_empty() {
        return Err(DndDataParseError::EmptyData);
    }

    let raw = std::str::from_utf8(slice)?;
    let mut path_list = Vec::new();
    // Accept both RFC 2483 CRLF (`\r\n`) and LF-only (`\n`) separators used by
    // GTK2/Lazarus file managers (e.g. Double Commander), and skip `#` comments.
    for line in raw.split('\n') {
        let uri = line.trim_end_matches('\r').trim_end_matches('\0');
        if uri.is_empty() || uri.starts_with('#') {
            continue;
        }
        let rest = uri
            .strip_prefix("file://")
            .ok_or_else(|| DndDataParseError::UnexpectedProtocol(uri.to_owned()))?;
        let raw_path = if rest.starts_with('/') {
            rest
        } else if rest.starts_with("localhost/") {
            &rest["localhost".len()..]
        } else if let Some(slash) = rest.find('/') {
            let host = &rest[..slash];
            let local_host = rustix::system::uname();
            if local_host.nodename().to_bytes() == host.as_bytes() {
                &rest[slash..]
            } else {
                return Err(DndDataParseError::HostnameSpecified(rest.to_owned()));
            }
        } else {
            return Err(DndDataParseError::HostnameSpecified(rest.to_owned()));
        };
        let path_str = percent_decode(raw_path.as_bytes()).decode_utf8()?.into_owned();
        let path = Path::new(&path_str).canonicalize()?;
        path_list.push(path);
    }
    if path_list.is_empty() {
        return Err(DndDataParseError::EmptyData);
    }
    Ok(path_list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lf_and_crlf_and_nul_terminated_uri_lists() {
        let a = std::env::temp_dir().canonicalize().unwrap();
        let a_str = a.to_str().unwrap();
        let lf = format!("file://{a_str}\nfile://localhost{a_str}\n\0");
        let parsed = parse_uri_list(lf.as_bytes()).unwrap();
        assert_eq!(parsed, vec![a.clone(), a.clone()]);

        let crlf = format!("# comment\r\nfile://{a_str}\r\nfile://{a_str}\r\n");
        let parsed = parse_uri_list(crlf.as_bytes()).unwrap();
        assert_eq!(parsed, vec![a.clone(), a]);
    }
}
