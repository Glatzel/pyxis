use std::collections::VecDeque;

use crossterm::event::KeyEvent;
use pyxis_nmea::common::{Identifier, Talker};
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::settings::SETTINGS;
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct TabSettings {}
impl super::ITab for TabSettings {
    fn handle_key(&mut self, _key: KeyEvent) {}
    fn handle_mouse(&mut self, _mouse: crossterm::event::MouseEvent) {}
    fn draw(
        &mut self,
        f: &mut ratatui::Frame<'_>,
        area: ratatui::layout::Rect,
        _raw_nmea: &VecDeque<(Talker, Identifier, String)>,
    ) -> mischief::Result<()> {
        let toml_str =
            toml::to_string_pretty(&*SETTINGS.lock()).expect("TOML serialize error: {e}");
        let paragraph = Paragraph::new(toml_str)
            .block(Block::default())
            .wrap(Wrap { trim: true });
        f.render_widget(paragraph, area);
        Ok(())
    }
    fn hint(&mut self) -> &'static [&'static str] { &[] }
}
